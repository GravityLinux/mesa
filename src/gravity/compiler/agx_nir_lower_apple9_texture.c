/* Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */
#include "agx_nir_texture.h"
#include "compiler/nir/nir_builder.h"
#include "gravity/lib/agx_hw.h"
#include "agx_compile_apple9.h"
#include "agx_compile_apple9_priv.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "gravity/lib/agx_abi.h"

static void
agx_nir_legalize_apple9_texture_sources(nir_shader *nir)
{
   /* Frontends and common image lowering can supply narrow LODs/coordinates.
    * Native lowering performs arithmetic in 32 bits before packing operands. */
   nir_tex_src_type_constraints constraints = {
      [nir_tex_src_coord] = {true, 32},
      [nir_tex_src_lod] = {true, 32},
      [nir_tex_src_bias] = {true, 32},
      [nir_tex_src_ms_index] = {true, 32},
      [nir_tex_src_comparator] = {true, 32},
      [nir_tex_src_ddx] = {true, 32},
      [nir_tex_src_ddy] = {true, 32},
      [nir_tex_src_offset] = {true, 32},
      [nir_tex_src_min_lod] = {true, 32},
   };
   nir_legalize_16bit_sampler_srcs(nir, constraints);
}

static bool
lower_texture_lod(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_txl && tex->op != nir_texop_txb &&
       tex->op != nir_texop_txf)
      return false;

   /* A separate source type makes this pass idempotent and prevents later
    * selection from treating packed integer bits as a floating-point LOD. */
   if (nir_tex_instr_src_index(tex, nir_tex_src_backend1) >= 0)
      return false;
   int source = nir_tex_instr_src_index(
      tex, tex->op == nir_texop_txb ? nir_tex_src_bias : nir_tex_src_lod);
   if (source < 0 || tex->src[source].src.ssa->bit_size != 32 ||
       tex->src[source].src.ssa->num_components != 1)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *lod = tex->src[source].src.ssa;
   nir_def *packed;
   if (tex->op == nir_texop_txf) {
      /* Integer levels occupy the integral part of the same signed Q6 field. */
      packed = nir_ishl_imm(b, lod, 22);
   } else {
      /* Preserve the established clamp order and floor, including negative
       * fractional inputs. Expose the entire conversion before preamble
       * extraction, so uniform LOD and bias do not repeat it in the main. */
      uint32_t fp_math_ctrl = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_fp_no_fast_math;
      nir_def *clamped = nir_fmin(b, nir_fmax(b, lod, nir_imm_float(b, -32.0f)),
                                  nir_imm_float(b, 2047.0f / 64.0f));
      nir_def *fixed =
         nir_f2i32(b, nir_ffloor(b, nir_fmul_imm(b, clamped, 64.0f)));
      packed = nir_ishl_imm(b, nir_iand_imm(b, fixed, 0xfff), 16);
      b->fp_math_ctrl = fp_math_ctrl;
   }
   nir_src_rewrite(&tex->src[source].src, packed);
   tex->src[source].src_type = nir_tex_src_backend1;
   return true;
}

bool
agx_nir_lower_apple9_texture_lod(nir_shader *shader)
{
   return nir_shader_instructions_pass(shader, lower_texture_lod,
                                       nir_metadata_control_flow, NULL);
}

/* A texel offset is applied separately at each selected mip level, before
 * wrapping and filtering. Express that contract with ordinary NIR fetches;
 * the backend supplies its private nearest sampler for those fetches. */
/* A handle-addressed descriptor carries the records otherwise published in
 * the per-draw sysvals. */
static nir_def *
descriptor_word(nir_builder *b, nir_def *handle, unsigned offset)
{
   nir_def *address = nir_pack_64_2x32_split(
      b, nir_iadd_imm(b, handle, offset),
      nir_imm_int(b, AGX_APPLE9_USC_BASE >> 32));
   /* EXP: descriptor records are constant for the draw; speculating them
    * lets the preamble hoist uniform sampler work out of control flow. */
   return nir_load_global_constant(b, 1, 32, address, .align_mul = 4,
      .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
}

static nir_def *
agx_apple9_texture_info(nir_builder *b, const nir_tex_instr *tex, unsigned field)
{
   int handle = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   if (handle >= 0)
      return descriptor_word(b, tex->src[handle].src.ssa,
                             AGX_APPLE9_DESCRIPTOR_TEXTURE_INFO + field * 4);
   return nir_load_ubo(
      b, 1, 32, nir_imm_int(b, AGX_APPLE9_GRAPHICS_SYSVAL_BINDING),
      nir_imm_int(b, AGX_APPLE9_TEXTURE_INFO_OFFSET +
                        tex->texture_index * AGX_APPLE9_TEXTURE_INFO_STRIDE +
                        field * 4),
      .align_mul = 4, .range = 4);
}

static nir_def *
wrap_texel(nir_builder *b, nir_def *i, nir_def *size, unsigned wrap)
{
   if (wrap == AGX_WRAP_REPEAT)
      return nir_imod(b, i, size);
   if (wrap == AGX_WRAP_MIRRORED_REPEAT) {
      nir_def *period = nir_ishl_imm(b, size, 1);
      nir_def *j = nir_imod(b, i, period);
      return nir_imin(b, j, nir_isub(b, nir_iadd_imm(b, period, -1), j));
   }
   return nir_iclamp(b, i, nir_imm_int(b, 0), nir_iadd_imm(b, size, -1));
}

static nir_def *
compare_depth(nir_builder *b, nir_def *ref, nir_def *depth, unsigned func)
{
   nir_def *test;
   switch (func) {
   case AGX_COMPARE_FUNC_NEVER:
      return nir_imm_float(b, 0);
   case AGX_COMPARE_FUNC_ALWAYS:
      return nir_imm_float(b, 1);
   case AGX_COMPARE_FUNC_LESS:
      test = nir_flt(b, ref, depth);
      break;
   case AGX_COMPARE_FUNC_LEQUAL:
      test = nir_fge(b, depth, ref);
      break;
   case AGX_COMPARE_FUNC_GREATER:
      test = nir_flt(b, depth, ref);
      break;
   case AGX_COMPARE_FUNC_GEQUAL:
      test = nir_fge(b, ref, depth);
      break;
   case AGX_COMPARE_FUNC_EQUAL:
      test = nir_feq(b, ref, depth);
      break;
   default:
      test = nir_fneu(b, ref, depth);
      break;
   }
   return nir_b2f32(b, test);
}

struct offset_sample {
   nir_tex_instr *tex;
   unsigned dims;
   nir_def *coord, *offset, *comparator, *layer;
   nir_def *base_size[3];
   nir_def *wrap[3], *min, *mag, *mip, *compare, *min_lod, *max_lod, *bias,
      *border, *custom_border, *shadow_border;
};

static nir_def *
agx_apple9_sampler_field(nir_builder *b, const nir_tex_instr *tex, unsigned field)
{
   int handle = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   if (handle >= 0)
      return descriptor_word(b, tex->src[handle].src.ssa,
                             AGX_APPLE9_DESCRIPTOR_RUNTIME_SAMPLER + field * 4);
   return nir_load_ubo(
      b, 1, 32, nir_imm_int(b, AGX_APPLE9_GRAPHICS_SYSVAL_BINDING),
      nir_imm_int(b, AGX_APPLE9_RUNTIME_SAMPLER_OFFSET +
                        tex->sampler_index * AGX_APPLE9_RUNTIME_SAMPLER_STRIDE +
                        4 * field),
      .align_mul = 4, .range = 4);
}

static bool
normalize_runtime_coordinates(nir_builder *b, nir_tex_instr *tex,
                              UNUSED void *data)
{
   /* Unnormalized samplers are restricted to single-level 1D/2D views.
    * The frontend has already expanded 1D to 2D with unit height, and may
    * have rewritten 2D as layer 0 of a one-layer array. Vulkan also forbids
    * them with ImplicitLod, Dref and Proj sampling and with any bias or
    * offset (VUID-vkCmdDraw-None-02703/02704/08610), whereas offset-free
    * OpImageGather (tg4) is valid and still needs normalization unless the
    * sampler is statically known to be normalized or the shader is internal. */
   if (b->shader->info.internal ||
       (tex->backend_flags & AGX_APPLE9_TEXTURE_NORMALIZED_SAMPLER) ||
       tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       (tex->is_array && !(tex->backend_flags & AGX_TEXTURE_FLAG_ARRAYED_2D)) ||
       nir_tex_instr_is_query(tex) || tex->op == nir_texop_txf ||
       tex->op == nir_texop_tex || tex->op == nir_texop_txb ||
       tex->is_shadow ||
       nir_tex_instr_src_index(tex, nir_tex_src_projector) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_bias) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0)
      return false;
   int src = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (src < 0 || tex->texture_index >= 32 || tex->sampler_index >= 32)
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   const bool known_unnorm =
      (tex->backend_flags & AGX_APPLE9_TEXTURE_UNNORMALIZED_SAMPLER) != 0;
   nir_def *is_pixel =
      known_unnorm
         ? NULL
         : nir_ine_imm(b,
                       agx_apple9_sampler_field(b, tex,
                                                AGX_APPLE9_SAMP_PIXEL_COORDS),
                       0);
   nir_def *one = known_unnorm ? NULL : nir_imm_float(b, 1.0f);
   nir_def *coord = tex->src[src].src.ssa;
   nir_def *scaled[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < coord->num_components; ++c) {
      if (c < 2) {
         /* Keep the per-axis scale factor (pixel_coords ? 1/size : 1.0)
          * uniform so preamble extraction hoists both frcp and the select out
          * of the main program, leaving only a compact FMUL per axis. */
         nir_def *inv =
            nir_frcp(b, nir_u2f32(b, agx_apple9_texture_info(b, tex, c)));
         nir_def *scale = known_unnorm ? inv : nir_bcsel(b, is_pixel, inv, one);
         scaled[c] = nir_fmul(b, nir_channel(b, coord, c), scale);
      } else {
         scaled[c] = nir_channel(b, coord, c);
      }
   }
   nir_src_rewrite(&tex->src[src].src,
                   nir_vec(b, scaled, coord->num_components));
   return true;
}

/* Explicit-LOD sample of tex's view and sampler outside the image on every
 * axis (keeping an array layer), returning either a 32-bit vec4 border color
 * or a scalar float32 shadow comparison against the custom border depth. */
static nir_def *
sample_border(nir_builder *b, nir_tex_instr *tex, nir_def *coord,
              nir_def *comparator, unsigned dims)
{
   static const nir_tex_src_type copied[] = {
      nir_tex_src_texture_deref, nir_tex_src_sampler_deref,
      nir_tex_src_texture_offset, nir_tex_src_sampler_offset,
      nir_tex_src_texture_handle, nir_tex_src_sampler_handle,
   };
   unsigned count = 2 + (tex->is_shadow ? 1 : 0);
   for (unsigned i = 0; i < ARRAY_SIZE(copied); ++i)
      count += nir_tex_instr_src_index(tex, copied[i]) >= 0;
   nir_tex_instr *bt = nir_tex_instr_create(b->shader, count);
   bt->op = nir_texop_txl;
   bt->sampler_dim = tex->sampler_dim;
   bt->is_array = tex->is_array;
   bt->is_shadow = tex->is_shadow;
   bt->is_new_style_shadow = tex->is_shadow;
   bt->coord_components = coord->num_components;
   bt->dest_type = tex->is_shadow
                      ? nir_type_float32
                      : (nir_alu_type_get_base_type(tex->dest_type) | 32);
   bt->texture_index = tex->texture_index;
   bt->sampler_index = tex->sampler_index;
   bt->backend_flags = tex->backend_flags | AGX_APPLE9_TEXTURE_BIASED_LEVEL;
   bt->can_speculate = tex->can_speculate;
   nir_def *comps[4];
   for (unsigned c = 0; c < coord->num_components; ++c)
      comps[c] = c < dims ? nir_imm_float(b, -16.0f) : nir_channel(b, coord, c);
   unsigned n = 0;
   bt->src[n++] = (nir_tex_src){
      .src_type = nir_tex_src_coord,
      .src = nir_src_for_ssa(nir_vec(b, comps, coord->num_components))};
   bt->src[n++] = (nir_tex_src){.src_type = nir_tex_src_lod,
                                .src = nir_src_for_ssa(nir_imm_float(b, 0))};
   if (tex->is_shadow) {
      bt->src[n++] = (nir_tex_src){.src_type = nir_tex_src_comparator,
                                   .src = nir_src_for_ssa(comparator)};
   }
   for (unsigned i = 0; i < ARRAY_SIZE(copied); ++i) {
      int src = nir_tex_instr_src_index(tex, copied[i]);
      if (src >= 0)
         bt->src[n++] = (nir_tex_src){.src_type = copied[i],
                                      .src = nir_src_for_ssa(tex->src[src].src.ssa)};
   }
   nir_def_init(&bt->instr, &bt->def, tex->is_shadow ? 1 : 4, 32);
   nir_builder_instr_insert(b, &bt->instr);
   return &bt->def;
}

static nir_def *
wrap_dynamic(nir_builder *b, nir_def *i, nir_def *size, nir_def *wrap)
{
   nir_def *edge = wrap_texel(b, i, size, AGX_WRAP_CLAMP_TO_EDGE);
   nir_def *repeat = wrap_texel(b, i, size, AGX_WRAP_REPEAT);
   nir_def *mirror = wrap_texel(b, i, size, AGX_WRAP_MIRRORED_REPEAT);
   nir_def *mirror_edge =
      nir_imin(b,
               nir_bcsel(b, nir_ilt_imm(b, i, 0),
                         nir_iadd_imm(b, nir_ineg(b, i), -1), i),
               nir_iadd_imm(b, size, -1));
   return nir_bcsel(
      b, nir_ieq_imm(b, wrap, AGX_WRAP_REPEAT), repeat,
      nir_bcsel(
         b, nir_ieq_imm(b, wrap, AGX_WRAP_MIRRORED_REPEAT), mirror,
         nir_bcsel(b, nir_ieq_imm(b, wrap, AGX_WRAP_MIRRORED_CLAMP_TO_EDGE),
                   mirror_edge, edge)));
}

static nir_def *
blend_taps(nir_builder *b, nir_def *a, nir_def *c, nir_def *weight, bool sparse)
{
   if (!sparse)
      return nir_flrp(b, a, c, weight);
   unsigned n = a->num_components - 1;
   nir_def *color = nir_flrp(b, nir_trim_vector(b, a, n),
                             nir_trim_vector(b, c, n), weight);
   nir_def *code = nir_ior(b, nir_channel(b, a, n), nir_channel(b, c, n));
   nir_scalar comps[5];
   for (unsigned i = 0; i < n; ++i)
      comps[i] = nir_get_scalar(color, i);
   comps[n] = nir_get_scalar(code, 0);
   return nir_vec_scalars(b, comps, n + 1);
}

static nir_def *
fetch(nir_builder *b, const struct offset_sample *s, nir_def *coord,
      nir_def *lod, nir_def *border)
{
   bool sparse = s->tex->is_sparse;
   unsigned color_comps =
      s->tex->is_shadow ? 4 : (s->tex->def.num_components - sparse);
   int handle = nir_tex_instr_src_index(s->tex, nir_tex_src_texture_handle);
   nir_tex_instr *txf = nir_tex_instr_create(b->shader, 2 + (handle >= 0));
   txf->op = nir_texop_txf;
   txf->sampler_dim = s->tex->sampler_dim;
   txf->is_array = s->tex->is_array;
   txf->is_sparse = sparse;
   txf->texture_index = s->tex->texture_index;
   txf->sampler_index = s->tex->sampler_index;
   txf->coord_components = coord->num_components;
   txf->dest_type = s->tex->dest_type;
   txf->src[0] = (nir_tex_src){.src_type = nir_tex_src_coord,
                               .src = nir_src_for_ssa(coord)};
   txf->src[1] =
      (nir_tex_src){.src_type = nir_tex_src_lod, .src = nir_src_for_ssa(lod)};
   if (handle >= 0) {
      txf->src[2] = (nir_tex_src){
         .src_type = nir_tex_src_texture_handle,
         .src = nir_src_for_ssa(s->tex->src[handle].src.ssa)};
   }
   nir_def_init(&txf->instr, &txf->def, color_comps + sparse, 32);
   nir_builder_instr_insert(b, &txf->instr);
   nir_def *border_val = nir_trim_vector(b, s->border, color_comps);
   if (sparse) {
      nir_scalar comps[5];
      for (unsigned i = 0; i < color_comps; ++i)
         comps[i] = nir_get_scalar(border_val, i);
      comps[color_comps] = nir_get_scalar(nir_imm_int(b, 0), 0);
      border_val = nir_vec_scalars(b, comps, color_comps + 1);
   }
   nir_def *value = nir_bcsel(b, border, border_val, &txf->def);
   if (!s->tex->is_shadow)
      return value;
   nir_def *result = nir_imm_float(b, 0);
   static_assert(AGX_COMPARE_FUNC_LEQUAL == 0 && AGX_COMPARE_FUNC_NEVER == 7,
                 "agx_compare_func range");
   for (unsigned f = AGX_COMPARE_FUNC_LEQUAL; f <= AGX_COMPARE_FUNC_NEVER; ++f)
      result = nir_bcsel(
         b, nir_ieq_imm(b, s->compare, f),
         compare_depth(b, s->comparator, nir_channel(b, value, 0), f),
         result);
   if (s->shadow_border && s->custom_border)
      result = nir_bcsel(b, nir_iand(b, border, s->custom_border),
                         s->shadow_border, result);
   if (!sparse)
      return result;
   return nir_vec2(b, result, nir_channel(b, value, color_comps));
}

static nir_def *
filter_level(nir_builder *b, const struct offset_sample *s, nir_def *lod,
             bool linear)
{
   nir_def *size[3], *base[3], *weight[3];
   for (unsigned c = 0; c < s->dims; ++c) {
      size[c] =
         nir_imax(b, nir_ushr(b, s->base_size[c], lod), nir_imm_int(b, 1));
      nir_def *p =
         nir_fmul(b, nir_channel(b, s->coord, c), nir_u2f32(b, size[c]));
      if (linear)
         p = nir_fadd_imm(b, p, -0.5);
      nir_def *floor = nir_ffloor(b, p);
      base[c] = nir_iadd(b, nir_f2i32(b, floor), nir_channel(b, s->offset, c));
      weight[c] = nir_fsub(b, p, floor);
   }
   unsigned count = linear ? 1u << s->dims : 1;
   nir_def *taps[8];
   for (unsigned tap = 0; tap < count; ++tap) {
      nir_def *coord[4];
      nir_def *border = nir_imm_false(b);
      for (unsigned c = 0; c < s->dims; ++c) {
         nir_def *i = nir_iadd_imm(b, base[c], (tap >> c) & 1);
         coord[c] = wrap_dynamic(b, i, size[c], s->wrap[c]);
         border = nir_ior(
            b, border,
            nir_iand(b,
                     nir_ieq_imm(b, s->wrap[c], AGX_WRAP_CLAMP_TO_BORDER),
                     nir_uge(b, i, size[c])));
      }
      if (s->tex->is_array)
         coord[s->dims] = s->layer;
      taps[tap] = fetch(b, s, nir_vec(b, coord, s->dims + s->tex->is_array),
                        lod, border);
   }
   /* Pair adjacent X taps, then Y and Z; no fixed registers or sampled values
    * escape this ordinary SSA filtering expression. */
   for (unsigned c = 0; linear && c < s->dims; ++c) {
      count /= 2;
      for (unsigned i = 0; i < count; ++i)
         taps[i] = blend_taps(b, taps[2 * i], taps[2 * i + 1], weight[c],
                              s->tex->is_sparse);
   }
   return taps[0];
}

static nir_def *
filter_dynamic(nir_builder *b, const struct offset_sample *s, nir_def *lod,
               nir_def *filter)
{
   /* Integer textures cannot be linearly filtered. Avoid emitting dead float
    * interpolation of integer texels even before constant folding. */
   if (!s->tex->is_shadow &&
       nir_alu_type_get_base_type(s->tex->dest_type) != nir_type_float)
      return filter_level(b, s, lod, false);
   nir_push_if(b, nir_ieq_imm(b, filter, AGX_FILTER_LINEAR));
   nir_def *linear = filter_level(b, s, lod, true);
   nir_push_else(b, NULL);
   nir_def *nearest = filter_level(b, s, lod, false);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, linear, nearest);
}

static nir_def *
first_level(nir_builder *b, const struct offset_sample *s, nir_def *lod,
            nir_def *lambda)
{
   nir_def *filter =
      nir_bcsel(b, nir_fge(b, nir_imm_float(b, 0), lambda), s->mag, s->min);
   return filter_dynamic(b, s, lod, filter);
}

/* textureGather returns one component of each texel in the level-zero 2x2
 * bilinear footprint, ordered (i0, j1), (i1, j1), (i1, j0), (i0, j0). Depth
 * comparisons apply to each texel.
 */
static nir_def *
gather(nir_builder *b, const struct offset_sample *s)
{
   nir_def *lod = nir_imm_int(b, 0);
   nir_def *base[2];
   for (unsigned c = 0; c < 2; ++c) {
      nir_def *p = nir_fadd_imm(b, nir_fmul(b, nir_channel(b, s->coord, c),
                                            nir_u2f32(b, s->base_size[c])),
                                -0.5);
      base[c] = nir_f2i32(b, nir_ffloor(b, p));
      if (s->offset)
         base[c] = nir_iadd(b, base[c], nir_channel(b, s->offset, c));
   }
   static const uint8_t taps[4][2] = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
   nir_def *result[5];
   nir_def *code = nir_imm_int(b, 0);
   for (unsigned tap = 0; tap < 4; ++tap) {
      nir_def *coord[3];
      nir_def *border = nir_imm_false(b);
      for (unsigned c = 0; c < 2; ++c) {
         nir_def *i = nir_iadd_imm(b, base[c], taps[tap][c]);
         coord[c] = wrap_dynamic(b, i, s->base_size[c], s->wrap[c]);
         border = nir_ior(
            b, border,
            nir_iand(b,
                     nir_ieq_imm(b, s->wrap[c], AGX_WRAP_CLAMP_TO_BORDER),
                     nir_uge(b, i, s->base_size[c])));
      }
      if (s->tex->is_array)
         coord[2] = s->layer;
      nir_def *value = fetch(b, s, nir_vec(b, coord, 2 + s->tex->is_array),
                             lod, border);
      result[tap] = s->tex->is_shadow ? nir_channel(b, value, 0)
                                      : nir_channel(b, value, s->tex->component);
      if (s->tex->is_sparse)
         code = nir_ior(b, code, nir_channel(b, value, value->num_components - 1));
   }
   if (s->tex->is_sparse) {
      result[4] = code;
      return nir_vec(b, result, 5);
   }
   return nir_vec(b, result, 4);
}

static nir_def *
sample_lod(nir_builder *b, const struct offset_sample *s)
{
   nir_tex_instr *tex = s->tex;
   int explicit_lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *lod;
   if (explicit_lod >= 0) {
      lod = tex->src[explicit_lod].src.ssa;
   } else if (tex->op != nir_texop_txd &&
              b->shader->info.stage != MESA_SHADER_FRAGMENT) {
      lod = nir_imm_float(b, 0);
   } else {
      nir_def *dx, *dy;
      if (tex->op == nir_texop_txd) {
         dx = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddx)].src.ssa;
         dy = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddy)].src.ssa;
      } else {
         nir_def *spatial = nir_trim_vector(b, s->coord, s->dims);
         dx = nir_ddx(b, spatial);
         dy = nir_ddy(b, spatial);
      }
      nir_def *xx = nir_imm_float(b, 0), *yy = nir_imm_float(b, 0);
      for (unsigned c = 0; c < s->dims; ++c) {
         nir_def *scale = nir_u2f32(b, s->base_size[c]);
         nir_def *x = nir_fmul(b, nir_channel(b, dx, c), scale);
         nir_def *y = nir_fmul(b, nir_channel(b, dy, c), scale);
         xx = nir_fadd(b, xx, nir_fmul(b, x, x));
         yy = nir_fadd(b, yy, nir_fmul(b, y, y));
      }
      lod = nir_fmul_imm(b, nir_flog2(b, nir_fmax(b, xx, yy)), 0.5);
   }
   int bias = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   if (bias >= 0)
      lod = nir_fadd(b, lod, tex->src[bias].src.ssa);
   lod = nir_fadd(b, lod, s->bias);
   /* A shader LOD clamp raises the sampler's minimum. */
   nir_def *min_lod = s->min_lod;
   int shader_min_lod = nir_tex_instr_src_index(tex, nir_tex_src_min_lod);
   if (shader_min_lod >= 0)
      min_lod = nir_fmax(b, min_lod, tex->src[shader_min_lod].src.ssa);
   return nir_fclamp(b, lod, min_lod, s->max_lod);
}

/* A native explicit-LOD sample of one mip level, with the texel offset applied
 * as a coordinate shift. Vulkan adds offsets to integer texel coordinates
 * before wrapping and filtering, so at a single level the offset equals
 * offset / level_size in normalised coordinates; the shift's rounding error
 * (about one ulp of the coordinate) is far below the sub-texel precision.
 */
static nir_def *
native_offset_level(nir_builder *b, const struct offset_sample *s,
                    nir_def *level)
{
   nir_tex_instr *tex = s->tex;
   static const nir_tex_src_type copied[] = {
      nir_tex_src_texture_deref, nir_tex_src_sampler_deref,
      nir_tex_src_texture_offset, nir_tex_src_sampler_offset,
      nir_tex_src_texture_handle, nir_tex_src_sampler_handle,
      nir_tex_src_comparator,
   };
   unsigned count = 2;
   for (unsigned i = 0; i < ARRAY_SIZE(copied); ++i)
      count += nir_tex_instr_src_index(tex, copied[i]) >= 0;
   nir_def *comps[4];
   for (unsigned c = 0; c < s->coord->num_components; ++c) {
      comps[c] = nir_channel(b, s->coord, c);
      if (c < s->dims) {
         nir_def *size =
            nir_umax(b, nir_ushr(b, s->base_size[c], level), nir_imm_int(b, 1));
         nir_def *shift = nir_fmul(b, nir_i2f32(b, nir_channel(b, s->offset, c)),
                                   nir_frcp(b, nir_u2f32(b, size)));
         comps[c] = nir_fadd(b, comps[c], shift);
      }
   }
   nir_tex_instr *nt = nir_tex_instr_create(b->shader, count);
   nt->op = nir_texop_txl;
   nt->sampler_dim = tex->sampler_dim;
   nt->is_array = tex->is_array;
   nt->is_shadow = tex->is_shadow;
   nt->is_new_style_shadow = tex->is_new_style_shadow;
   nt->is_sparse = tex->is_sparse;
   nt->coord_components = s->coord->num_components;
   nt->dest_type = tex->dest_type;
   nt->texture_index = tex->texture_index;
   nt->sampler_index = tex->sampler_index;
   nt->backend_flags = tex->backend_flags | AGX_APPLE9_TEXTURE_BIASED_LEVEL;
   nt->can_speculate = tex->can_speculate;
   unsigned n = 0;
   nt->src[n++] = (nir_tex_src){
      .src_type = nir_tex_src_coord,
      .src = nir_src_for_ssa(nir_vec(b, comps, s->coord->num_components))};
   nt->src[n++] = (nir_tex_src){.src_type = nir_tex_src_lod,
                                .src = nir_src_for_ssa(nir_i2f32(b, level))};
   for (unsigned i = 0; i < ARRAY_SIZE(copied); ++i) {
      int src = nir_tex_instr_src_index(tex, copied[i]);
      if (src >= 0)
         nt->src[n++] = (nir_tex_src){.src_type = copied[i],
                                      .src = nir_src_for_ssa(tex->src[src].src.ssa)};
   }
   nir_def_init(&nt->instr, &nt->def, tex->def.num_components, tex->def.bit_size);
   nir_builder_instr_insert(b, &nt->instr);
   return &nt->def;
}

bool
agx_apple9_texture_native_offset(const nir_tex_instr *tex, uint16_t *bits)
{
   int offset = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   /* The shape of an encodable offset. Whether the sample's final form has
    * a measured offset variant is decided by the backend, which lowers the
    * offset otherwise (AGX_APPLE9_TEXTURE_OFFSET_FALLBACK). */
   bool has_min_lod =
      nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0 ||
      nir_tex_instr_src_index(tex, nir_tex_src_backend2) >= 0;
   if (offset < 0 || !nir_src_is_const(tex->src[offset].src) ||
       tex->op == nir_texop_txf ||
       (tex->backend_flags & AGX_APPLE9_TEXTURE_OFFSET_FALLBACK) ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
        tex->op != nir_texop_txl && tex->op != nir_texop_txd &&
        tex->op != nir_texop_tg4) ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_3D) ||
       /* Minimum-LOD + offset is native for non-shadow 2D/2D-array/3D
        * tex/txb/txd (0x02c1/0x0249, 0x03c1/0x0349, 0x0391/0x02d9/0x0359),
        * 2D shadow tex/txb/txd (0x0261/0x02e1/0x0269), and 2D-array shadow
        * bindless tex (0x0361) or txd (0x0369). */
       (has_min_lod &&
        (tex->sampler_dim == GLSL_SAMPLER_DIM_3D
            ? (tex->is_shadow ||
               (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
                tex->op != nir_texop_txd))
            : (tex->is_shadow
                  ? (tex->is_array
                        ? (tex->op != nir_texop_txd &&
                           (tex->op != nir_texop_tex ||
                            nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) < 0))
                        : (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
                           tex->op != nir_texop_txd))
                  : (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
                     tex->op != nir_texop_txd)))))
      return false;
   unsigned dims = tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2;
   nir_src src = tex->src[offset].src;
   if (src.ssa->num_components < dims)
      return false;
   uint16_t packed = 0;
   for (unsigned c = 0; c < dims; ++c) {
      int64_t v = nir_src_comp_as_int(src, c);
      if (v < -8 || v > 7)
         return false;
      packed |= (uint16_t)(v & 15) << (4 * c);
   }
   if (bits)
      *bits = packed;
   return true;
}

static bool
agx_nir_lower_apple9_texture_offsets(nir_shader *nir, const char **reason)
{
   agx_nir_legalize_apple9_texture_sources(nir);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;
   nir_foreach_block_safe(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         int offset = nir_tex_instr_src_index(tex, nir_tex_src_offset);
         /* Gathers without offsets are native. */
         bool is_gather = tex->op == nir_texop_tg4;
         if (offset < 0 || tex->op == nir_texop_txf)
            continue;
         /* The sample instruction encodes these offsets itself unless the
          * backend finds no offset form for the sample's final form. It then
          * lowers the offset with runtime sampler state. */
         if (agx_apple9_texture_native_offset(tex, NULL))
            continue;
         if ((tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
              tex->op != nir_texop_txl && tex->op != nir_texop_txd &&
              !is_gather) ||
             tex->texture_index >= 32 || tex->sampler_index >= 32 ||
             (tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
              (tex->sampler_dim != GLSL_SAMPLER_DIM_3D || is_gather))) {
            *reason =
               "Apple9 software sampling requires a bound 2D, array, or 3D texture";
            return false;
         }
         unsigned dims = tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2;
         struct offset_sample s = {
            .tex = tex,
            .dims = dims,
            .coord =
               tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src.ssa,
            .offset = offset >= 0 ? tex->src[offset].src.ssa : NULL};
         b.cursor = nir_before_instr(instr);
         if (tex->is_shadow) {
            s.comparator =
               tex->src[nir_tex_instr_src_index(tex, nir_tex_src_comparator)]
                  .src.ssa;
         }
         for (unsigned c = 0; c < s.dims; ++c)
            s.wrap[c] = agx_apple9_sampler_field(&b, tex,
                                      AGX_APPLE9_SAMP_WRAP_S + c);
         s.min = agx_apple9_sampler_field(&b, tex, AGX_APPLE9_SAMP_MIN);
         s.mag = agx_apple9_sampler_field(&b, tex, AGX_APPLE9_SAMP_MAG);
         s.mip = agx_apple9_sampler_field(&b, tex, AGX_APPLE9_SAMP_MIP);
         s.compare =
            agx_apple9_sampler_field(&b, tex, AGX_APPLE9_SAMP_COMPARE);
         s.min_lod =
            agx_apple9_sampler_field(&b, tex, AGX_APPLE9_SAMP_MIN_LOD);
         s.max_lod =
            agx_apple9_sampler_field(&b, tex, AGX_APPLE9_SAMP_MAX_LOD);
         s.bias =
            agx_apple9_sampler_field(&b, tex, AGX_APPLE9_SAMP_BIAS);
         nir_def *preset =
            agx_apple9_sampler_field(&b, tex, AGX_APPLE9_SAMP_BORDER);
         bool floating =
            tex->is_shadow ||
            nir_alu_type_get_base_type(tex->dest_type) == nir_type_float;
         nir_def *one = floating ? nir_imm_float(&b, 1) : nir_imm_int(&b, 1);
         nir_def *rgb = nir_bcsel(&b, nir_ieq_imm(&b, preset, 2), one,
                                  nir_imm_int(&b, 0));
         nir_def *alpha = nir_bcsel(&b, nir_ine_imm(&b, preset, 0), one,
                                    nir_imm_int(&b, 0));
         /* Fetches use the view's composed format/component swizzle. Apply
          * that same mapping to software border taps before selecting a
          * gather component, including constant zero/one channels.
          */
         nir_def *swizzle = agx_apple9_texture_info(&b, tex, 7);
         nir_def *rgba[4];
         for (unsigned c = 0; c < 4; ++c) {
            nir_def *channel =
               nir_iand_imm(&b, nir_ushr_imm(&b, swizzle, 3 * c), 7);
            nir_def *value = nir_bcsel(&b, nir_ieq_imm(&b, channel, PIPE_SWIZZLE_W),
                                       alpha, rgb);
            value = nir_bcsel(&b, nir_ieq_imm(&b, channel, PIPE_SWIZZLE_1), one, value);
            rgba[c] = nir_bcsel(&b, nir_ieq_imm(&b, channel, PIPE_SWIZZLE_0),
                                 nir_imm_int(&b, 0), value);
         }
         s.border = nir_vec(&b, rgba, 4);
         /* A custom border colour (preset 3) is known only to the native
          * sampler record, in the view's encoding. Take it from the
          * hardware: an explicit-LOD sample outside the image on every
          * axis returns the swizzled border (or the native shadow depth
          * comparison against the custom border depth for shadow gathers). */
         s.custom_border = nir_ieq_imm(&b, preset, 3);
         nir_def *shadow_default = tex->is_shadow ? nir_imm_float(&b, 0) : NULL;
         nir_push_if(&b, s.custom_border);
         nir_def *custom =
            sample_border(&b, tex, s.coord, s.comparator, s.dims);
         nir_pop_if(&b, NULL);
         if (tex->is_shadow)
            s.shadow_border = nir_if_phi(&b, custom, shadow_default);
         else
            s.border = nir_if_phi(&b, custom, s.border);
         for (unsigned c = 0; c < s.dims; ++c)
            s.base_size[c] = agx_apple9_texture_info(&b, tex, c);
         if (tex->is_array) {
            s.layer = nir_f2i32(
               &b,
               nir_ffloor(
                  &b, nir_fadd_imm(&b, nir_channel(&b, s.coord, s.dims), 0.5)));
            s.layer = nir_iclamp(
               &b, s.layer, nir_imm_int(&b, 0),
               nir_iadd_imm(&b, agx_apple9_texture_info(&b, tex, 2), -1));
         }
         if (is_gather) {
            nir_def_replace(&tex->def, gather(&b, &s));
            progress = true;
            continue;
         }
         nir_def *lambda = sample_lod(&b, &s);
         nir_def *last =
            nir_iadd_imm(&b, agx_apple9_texture_info(&b, tex, 3), -1);
         nir_def *level =
            nir_fclamp(&b, lambda, nir_imm_float(&b, 0), nir_i2f32(&b, last));
         nir_def *nearest_lod = nir_imax(
            &b,
            nir_iadd_imm(
               &b, nir_f2i32(&b, nir_fceil(&b, nir_fadd_imm(&b, level, 0.5))),
               -1),
            nir_imm_int(&b, 0));
         nir_def *lod = nir_bcsel(
            &b, nir_ieq_imm(&b, s.mip, AGX_MIP_FILTER_NONE),
            nir_imm_int(&b, 0),
            nir_bcsel(&b, nir_ieq_imm(&b, s.mip, AGX_MIP_FILTER_NEAREST),
                      nearest_lod, nir_f2i32(&b, nir_ffloor(&b, level))));
         /* Runtime sampler state: let the hardware filter each level when
          * an explicit integer LOD selects exactly the level(s) the
          * software path would filter. That holds unless level 0 is
          * minified with differing min/mag filters (an explicit LOD of 0
          * selects the magnification filter), or the sampler's LOD clamp
          * would move the explicit LOD off the integer level.
          */
         nir_def *next = nir_imin(&b, nir_iadd_imm(&b, lod, 1), last);
         nir_def *linear = nir_ieq_imm(&b, s.mip, AGX_MIP_FILTER_LINEAR);
         nir_def *fast = nir_iand(
            &b,
            nir_ior(&b, nir_ieq(&b, s.min, s.mag),
                    nir_ior(&b, nir_fge(&b, nir_imm_float(&b, 0), lambda),
                            nir_ige_imm(&b, lod, 1))),
            nir_iand(&b, nir_fge(&b, nir_i2f32(&b, lod), s.min_lod),
                     nir_ior(&b, nir_inot(&b, linear),
                             nir_fge(&b, s.max_lod, nir_i2f32(&b, next)))));
         nir_push_if(&b, fast);
         nir_def *native = native_offset_level(&b, &s, lod);
         if (floating) {
            nir_push_if(&b, linear);
            nir_def *second = native_offset_level(&b, &s, next);
            nir_def *mixed =
               blend_taps(&b, native, second, nir_ffract(&b, level), tex->is_sparse);
            nir_pop_if(&b, NULL);
            native = nir_if_phi(&b, mixed, native);
         }
         nir_push_else(&b, NULL);
         nir_def *value = first_level(&b, &s, lod, lambda);
         if (floating) {
            nir_push_if(&b, linear);
            nir_def *second = filter_dynamic(&b, &s, next, s.min);
            nir_def *mixed = blend_taps(&b, value, second, nir_ffract(&b, level),
                                        tex->is_sparse);
            nir_pop_if(&b, NULL);
            value = nir_if_phi(&b, mixed, value);
         }
         nir_pop_if(&b, NULL);
         value = nir_if_phi(&b, native, value);
         nir_def_rewrite_uses(&tex->def, value);
         nir_instr_remove(instr);
         progress = true;
      }
   }
   nir->info.flrp_lowered = false;
   nir_progress(progress, impl, nir_metadata_none);
   return true;
}

bool
agx_nir_lower_apple9_runtime_sampler_state(nir_shader *nir, const char **reason)
{
   agx_nir_legalize_apple9_texture_sources(nir);
   nir_shader_tex_pass(nir, normalize_runtime_coordinates,
                       nir_metadata_control_flow, NULL);
   return agx_nir_lower_apple9_texture_offsets(nir, reason);
}

/* Rectangle textures share the ordinary 2D descriptor. The common texture
 * pass normalizes their coordinates; explicit gradients need the same scale.
 * Integer fetches use level zero without any coordinate normalization. */
static bool
apple9_lower_rectangle(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_RECT)
      return false;

   b->cursor = nir_before_instr(instr);
   if (tex->op == nir_texop_txf) {
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      if (nir_tex_instr_src_index(tex, nir_tex_src_lod) < 0 &&
          nir_tex_instr_src_index(tex, nir_tex_src_backend1) < 0)
         nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_int(b, 0));
      return true;
   }

   if (tex->op != nir_texop_txd)
      return false;

   nir_def *scale = nir_frcp(b, nir_i2f32(b, nir_get_texture_size(b, tex)));
   for (unsigned i = 0; i < tex->num_srcs; ++i) {
      if (tex->src[i].src_type == nir_tex_src_ddx ||
          tex->src[i].src_type == nir_tex_src_ddy)
         nir_src_rewrite(&tex->src[i].src,
                        nir_fmul(b, tex->src[i].src.ssa, scale));
   }
   return true;
}

/* Compute has no implicit texture-unit footprint. Derive it from the declared
 * derivative group, using the same spatial coordinates as explicit gradients.
 * Array layers and shadow comparisons never participate in the footprint. */
static bool
apple9_lower_compute_lod_query(nir_builder *b, nir_instr *instr, void *data)
{
   if (b->shader->info.stage != MESA_SHADER_COMPUTE ||
       b->shader->info.derivative_group != DERIVATIVE_GROUP_LINEAR ||
       instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_lod)
      return false;

   b->cursor = nir_before_instr(instr);
   unsigned dims = tex->sampler_dim == GLSL_SAMPLER_DIM_1D ? 1 :
                   tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
                   tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ? 3 : 2;
   int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *p = nir_trim_vector(b, tex->src[coord].src.ssa, dims);
   nir_def *dx = nir_ddx(b, p), *dy = nir_ddy(b, p);
   bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   if (cube) {
      /* Project each derivative onto the selected face with the quotient
       * rule. Signs of the face axes do not affect the footprint length. */
      nir_def *a = nir_fabs(b, p);
      nir_def *x = nir_channel(b, a, 0), *y = nir_channel(b, a, 1);
      nir_def *z = nir_channel(b, a, 2);
      nir_def *use_z = nir_fge(b, z, nir_fmax(b, x, y));
      nir_def *use_y = nir_fge(b, y, nir_fmax(b, x, z));
      unsigned xzy[] = {0, 2, 1}, yzx[] = {1, 2, 0};
      nir_def *values[] = {p, dx, dy};
      for (unsigned i = 0; i < 3; ++i)
         values[i] = nir_bcsel(b, use_z, values[i],
            nir_bcsel(b, use_y, nir_swizzle(b, values[i], xzy, 3),
                                 nir_swizzle(b, values[i], yzx, 3)));
      nir_def *rcp = nir_frcp(b, nir_channel(b, values[0], 2));
      nir_def *uv = nir_fmul(b, nir_trim_vector(b, values[0], 2), rcp);
      for (unsigned i = 1; i < 3; ++i)
         values[i] = nir_fmul(b, nir_fmul_imm(b, rcp, 0.5),
            nir_fsub(b, nir_trim_vector(b, values[i], 2),
                        nir_fmul(b, uv, nir_channel(b, values[i], 2))));
      dx = values[1];
      dy = values[2];
      dims = 2;
   }
   nir_def *size[3];
   for (unsigned c = 0; c < dims; ++c)
      size[c] = nir_u2f32(b, agx_apple9_texture_info(b, tex, cube ? 0 : c));
   nir_def *extent = nir_vec(b, size, dims);
   dx = nir_fmul(b, dx, extent);
   dy = nir_fmul(b, dy, extent);
   nir_def *xx = nir_fdot(b, dx, dx), *yy = nir_fdot(b, dy, dy);
   nir_def *major = nir_fmax(b, xx, yy);
   /* Native 2D anisotropic sampling uses footprint area divided by its
    * longest derivative. This also handles nonorthogonal and rank-one
    * footprints; the shorter derivative's length would overestimate them.
    * Native 3D sampling is isotropic. Cube gradients are lowered to scalar
    * LODs by the common texture pass. */
   if (!cube && tex->sampler_dim != GLSL_SAMPLER_DIM_3D) {
      nir_def *area = dims == 1 ? nir_imm_float(b, 0) :
         nir_fsub(b, nir_fmul(b, nir_channel(b, dx, 0), nir_channel(b, dy, 1)),
                     nir_fmul(b, nir_channel(b, dx, 1), nir_channel(b, dy, 0)));
      nir_def *minor = nir_bcsel(b, nir_flt(b, nir_imm_float(b, 0), major),
         nir_fdiv(b, nir_fmul(b, area, area), major), nir_imm_float(b, 0));
      nir_def *aniso = agx_apple9_sampler_field(b, tex, AGX_APPLE9_SAMP_MAX_ANISOTROPY);
      aniso = nir_fmax(b, aniso, nir_imm_float(b, 1.0));
      major = nir_fmax(b, minor, nir_fdiv(b, major, nir_fmul(b, aniso, aniso)));
   }
   nir_def *lod = nir_fmul_imm(b, nir_flog2(b, major), 0.5);
   int bias_src = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   nir_def *bias = bias_src >= 0 ? nir_f2f32(b, tex->src[bias_src].src.ssa) :
                                 nir_imm_float(b, 0);
   if (nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) < 0) {
      nir_def *state_bias = nir_load_ubo(b, 1, 32,
         nir_imm_int(b, AGX_APPLE9_GRAPHICS_SYSVAL_BINDING),
         nir_imm_int(b, AGX_APPLE9_SAMPLER_BIAS_OFFSET + tex->sampler_index * 4),
         .align_mul = 4, .range = 4);
      bias = nir_fadd(b, bias, state_bias);
   }
   /* Honeykrisp advertises maxSamplerLodBias = 15. */
   bias = nir_fclamp(b, bias, nir_imm_float(b, -15), nir_imm_float(b, 15));
   lod = nir_fadd(b, lod, bias);
   nir_def *level = nir_fclamp(b, lod,
      agx_apple9_sampler_field(b, tex, AGX_APPLE9_SAMP_MIN_LOD),
      agx_apple9_sampler_field(b, tex, AGX_APPLE9_SAMP_MAX_LOD));
   nir_def *mip = agx_apple9_sampler_field(b, tex, AGX_APPLE9_SAMP_MIP);
   nir_def *levels = agx_apple9_texture_info(b, tex, 3);
   level = nir_fclamp(b, level, nir_imm_float(b, 0),
                        nir_u2f32(b, nir_iadd_imm(b, levels, -1)));
   int view_min = nir_tex_instr_src_index(tex, nir_tex_src_min_lod);
   if (view_min >= 0)
      level = nir_fmax(b, level, nir_f2f32(b, tex->src[view_min].src.ssa));
   level = nir_bcsel(b, nir_ieq_imm(b, mip, AGX_MIP_FILTER_NEAREST),
      nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, level, 0.5)), -1.0), level);
   level = nir_bcsel(b, nir_ieq_imm(b, mip, AGX_MIP_FILTER_NONE),
                       nir_imm_float(b, 0), level);
   nir_def *result = nir_bcsel(b, nir_ieq_imm(b, levels, 0),
      nir_imm_vec2(b, 0, 0), nir_vec2(b, level, lod));
   nir_def_rewrite_uses(&tex->def, result);
   nir_instr_remove(instr);
   return true;
}

/* LOD queries use the texture unit's derivative and clamp machinery. The
 * hardware returns continuous LODs; GL additionally applies mip selection to
 * the first component. Bias goes through the normal sample-bias operand. */
static bool
apple9_lower_texture_lod_query(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_lod)
      return false;
   /* LOD queries have spatial coordinates only, even for array/shadow
    * samplers. Supply the native array operand without reading a nonexistent
    * NIR component; comparison does not participate in a LOD query. */
   if (tex->is_array && (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
                         tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE)) {
      int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      if (coord < 0)
         return false;
      b->cursor = nir_before_instr(instr);
      nir_def *coords = tex->src[coord].src.ssa;
      unsigned spatial = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ? 3 : 2;
      nir_src_rewrite(&tex->src[coord].src,
         nir_pad_vector_imm_int(b, nir_trim_vector(b, coords, spatial), 0,
                                spatial + 1));
      tex->coord_components = spatial + 1;
   }
   tex->is_shadow = false;
   tex->is_new_style_shadow = false;
   /* Always query in the biased form, with a zero bias if there is none:
    * table-addressed samplers get their state bias added this way, and a
    * descriptor-addressed query in the unbiased form returns a different
    * LOD (glsl.texture_functions textureclamp *_bias, cube-array bias). */
   if (nir_tex_instr_src_index(tex, nir_tex_src_bias) < 0) {
      b->cursor = nir_before_instr(instr);
      nir_tex_instr_add_src(tex, nir_tex_src_bias, nir_imm_float(b, 0));
   }
   tex->op = nir_texop_txb;
   tex->backend_flags |= AGX_APPLE9_TEXTURE_LOD_QUERY;
   /* As a sample, the instruction has a sample's destination size; the
    * query result is its first two components. Leaving the two-component
    * destination fails NIR validation after the next pass with progress. */
   b->cursor = nir_after_instr(instr);
   tex->def.num_components = nir_tex_instr_dest_size(tex);
   nir_def *result =
      nir_vec2(b, nir_channel(b, &tex->def, 0), nir_channel(b, &tex->def, 1));
   nir_def_rewrite_uses_after(&tex->def, result);
   return true;
}

static nir_def *
apple9_fetch_buffer(nir_builder *b, const nir_tex_instr *orig, nir_def *index)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->texture_index = orig->texture_index;
   tex->sampler_index = APPLE9_FETCH_SAMPLER;
   tex->dest_type = orig->dest_type;
   tex->coord_components = 2;
   /* The caller bounds the logical buffer element before this physical 2D
    * access. Buffer views have no image levels/layers/sample metadata; do not
    * reinterpret that metadata when the ordinary image-fetch pass runs. */
   tex->backend_flags |= AGX_APPLE9_TEXTURE_FETCH_BOUNDED;
   tex->src[0].src_type = nir_tex_src_coord;
   tex->src[0].src = nir_src_for_ssa(
      nir_vec2(b, nir_umod_imm(b, index, AGX_TEXTURE_BUFFER_WIDTH),
                  nir_udiv_imm(b, index, AGX_TEXTURE_BUFFER_WIDTH)));
   tex->src[1].src_type = nir_tex_src_lod;
   tex->src[1].src = nir_src_for_ssa(nir_imm_int(b, 0));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

/* Linear 2D descriptors cover buffer views independently of the underlying
 * buffer allocation. RGB32 has no native format: fetch three scalar words and
 * apply the logical view's swizzle after assembling the texel. */
static bool
apple9_lower_buffer_texture(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_BUF || tex->op != nir_texop_txf)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *index = nir_steal_tex_src(tex, nir_tex_src_coord);
   nir_def *size = agx_apple9_texture_info(b, tex, 0);
   nir_if *valid = nir_push_if(b, nir_ult(b, index, size));
   nir_if *rgb32 = nir_push_if(b,
      nir_ine_imm(b, agx_apple9_texture_info(b, tex, 5), 0));
   nir_def *components[4];
   nir_def *scalar_index = nir_imul_imm(b, index, 3);
   for (unsigned c = 0; c < 3; ++c)
      components[c] = nir_channel(b,
         apple9_fetch_buffer(b, tex, nir_iadd_imm(b, scalar_index, c)), 0);
   bool floating = nir_alu_type_get_base_type(tex->dest_type) == nir_type_float;
   components[3] = floating ? nir_imm_float(b, 1) : nir_imm_int(b, 1);
   nir_def *swizzle = agx_apple9_texture_info(b, tex, 6);
   nir_def *rgba[4];
   for (unsigned c = 0; c < 4; ++c) {
      nir_def *channel = nir_iand_imm(b, nir_ushr_imm(b, swizzle, c * 3), 7);
      rgba[c] = nir_imm_int(b, 0);
      for (unsigned j = 0; j < 4; ++j)
         rgba[c] = nir_bcsel(b, nir_ieq_imm(b, channel, j), components[j], rgba[c]);
      rgba[c] = nir_bcsel(b, nir_ieq_imm(b, channel, PIPE_SWIZZLE_1),
                         components[3], rgba[c]);
   }
   nir_def *assembled = nir_vec4(b, rgba[0], rgba[1], rgba[2], rgba[3]);
   nir_push_else(b, rgb32);
   nir_def *native = apple9_fetch_buffer(b, tex, index);
   nir_pop_if(b, rgb32);
   nir_def *result = nir_if_phi(b, assembled, native);
   nir_push_else(b, valid);
   nir_def *zero = nir_imm_ivec4(b, 0, 0, 0, 0);
   nir_pop_if(b, valid);
   result = nir_if_phi(b, result, zero);
   nir_def_rewrite_uses(&tex->def, nir_trim_vector(b, result, tex->def.num_components));
   nir_instr_remove(instr);
   return true;
}

/* Native hardware min_lod_clamp for gradient samples: 2D (0x0114 / 0x0249),
 * 2D shadow (0x0134 / 0x0269), 2D-array (0x051c / 0x0349), 2D-array shadow
 * with offset (0x0369), and 3D (0x219c / 0x0359). */
static bool
apple9_native_min_lod_grad(const nir_tex_instr *tex)
{
   if (tex->op != nir_texop_txd ||
       nir_tex_instr_src_index(tex, nir_tex_src_min_lod) < 0)
      return false;
   bool has_offset = nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0;
   if (tex->is_shadow) {
      if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D)
         return false;
      if (tex->is_array)
         return has_offset && agx_apple9_texture_native_offset(tex, NULL);
      return !has_offset || agx_apple9_texture_native_offset(tex, NULL);
   }
   if (has_offset)
      return (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
              tex->sampler_dim == GLSL_SAMPLER_DIM_3D) &&
             agx_apple9_texture_native_offset(tex, NULL);
   return tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
          tex->sampler_dim == GLSL_SAMPLER_DIM_3D;
}

/* Native hardware min_lod_clamp for fragment implicit and biased samples:
 * 2D (0x0804 / 0x02c1), 2D-array (0x040c / 0x03c1), 3D (0x2180 / 0x0391 and
 * 0x2190 / 0x02d9), Cube implicit (0x0810), bindless Cube-array implicit
 * (0x0c10), Depth2D (0x0820 / 0x0261 and 0x0824 / 0x02e1), and bindless
 * Depth2D-array implicit (0x0c20 / 0x0361). */
static bool
apple9_native_min_lod_sample(const nir_tex_instr *tex, mesa_shader_stage stage)
{
   if (stage != MESA_SHADER_FRAGMENT ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txb) ||
       nir_tex_instr_src_index(tex, nir_tex_src_min_lod) < 0)
      return false;
   const bool bindless_sampler =
      nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0;
   if (nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0) {
      if (!agx_apple9_texture_native_offset(tex, NULL))
         return false;
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_3D)
         return !tex->is_shadow;
      if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D)
         return false;
      if (!tex->is_shadow)
         return true;
      return !tex->is_array || (tex->op == nir_texop_tex && bindless_sampler);
   }
   const bool cube_as_array = !!(tex->backend_flags & AGX_APPLE9_TEXTURE_CUBE_AS_ARRAY);
   if (tex->is_shadow) {
      if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D)
         return false;
      return !tex->is_array || (tex->op == nir_texop_tex && bindless_sampler);
   }
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_3D || cube_as_array)
      return true;
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE)
      return tex->op == nir_texop_tex && (!tex->is_array || bindless_sampler);
   return false;
}

/* Whether a texture operation's final form, after the remaining backend
 * rewrites (implicit 3D and comparison samples become bias-0 samples), has a
 * measured offset encoding. Mirrors selection (see the texture emitters). */
static bool
apple9_offset_form_encodable(const nir_tex_instr *tex)
{
   const bool volume = tex->coord_components >= 3 || tex->is_shadow;
   const bool bindless_sampler =
      nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0;
   unsigned dimension = 0;
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE)
      return false;
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_3D)
      dimension = 3;
   /* 2D arrays pack the layer with the LOD (dimension 2). */
   if (tex->is_array)
      dimension = 2;
   bool min_lod = nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0 ||
                  nir_tex_instr_src_index(tex, nir_tex_src_backend2) >= 0;
   if (min_lod) {
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_3D)
         return !tex->is_shadow &&
                (tex->op == nir_texop_tex || tex->op == nir_texop_txb ||
                 tex->op == nir_texop_txd);
      if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D)
         return false;
      if (tex->is_shadow) {
         if (dimension == 0)
            return tex->op == nir_texop_tex || tex->op == nir_texop_txb ||
                   tex->op == nir_texop_txd;
         return dimension == 2 &&
                ((tex->op == nir_texop_tex && bindless_sampler) ||
                 tex->op == nir_texop_txd);
      }
      /* 2D-array bias+min_lod+offset uses explicit mode 0x03c1; grad uses 0x0349. */
      if (dimension == 2)
         return tex->op == nir_texop_tex || tex->op == nir_texop_txb ||
                tex->op == nir_texop_txd;
   }
   bool explicit_lod = false, bias = false, gradient = false;
   switch (tex->op) {
   case nir_texop_tg4:
      /* 2D-array gathers use implicit 0x0408/0x0420 (+offset 0x0301/0x0321).
       * Non-array comparison gathers select explicit-LOD; plain 2D implicit. */
      if (dimension == 3)
         return false;
      explicit_lod = tex->is_shadow && dimension != 2;
      break;
   case nir_texop_txd:
      gradient = true;
      break;
   case nir_texop_txl:
      explicit_lod = true;
      break;
   case nir_texop_txb:
      /* 2D-array shadow txb lowers to txd (offset mode 0x0329). */
      if (dimension == 2 && tex->is_shadow) {
         gradient = true;
         break;
      }
      explicit_lod = bias = true;
      break;
   case nir_texop_tex:
      if (dimension == 2 && !min_lod) {
         /* Table-addressed 2D-array tex becomes txb (or txd for shadow) in
          * apple9_lower_sampler_bias / apple9_lower_implicit_gradients. */
         if (!bindless_sampler) {
            if (tex->is_shadow)
               gradient = true;
            else
               explicit_lod = bias = true;
         } else {
            explicit_lod = bias = false;
         }
      } else {
         explicit_lod = bias = volume || min_lod;
      }
      break;
   default:
      return false;
   }
   uint16_t mode = agx_apple9_texture_mode(explicit_lod, gradient, bias,
                                           dimension, tex->is_shadow, min_lod);
   return agx_apple9_texture_offset_mode(mode, NULL);
}

static bool
apple9_flag_unencodable_offsets(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (nir_tex_instr_src_index(tex, nir_tex_src_offset) < 0 ||
       apple9_offset_form_encodable(tex))
      return false;
   tex->backend_flags |= AGX_APPLE9_TEXTURE_OFFSET_FALLBACK;
   *(bool *)data = true;
   return true;
}

static bool
apple9_lower_implicit_gradients(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   bool compute = b->shader->info.stage == MESA_SHADER_COMPUTE &&
                  b->shader->info.derivative_group == DERIVATIVE_GROUP_LINEAR;
   if (!compute && b->shader->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (!compute) {
      bool bindless_sampler =
         nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0;
      if (!(tex->is_array && tex->is_shadow &&
            tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
            !(tex->op == nir_texop_tex && bindless_sampler) &&
            !apple9_native_min_lod_sample(tex, b->shader->info.stage)))
         return false;
   }
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txb)
      return false;
   b->cursor = nir_before_instr(instr);
   int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   /* Projection, including the shadow comparator, is already lowered. */
   assert(nir_tex_instr_src_index(tex, nir_tex_src_projector) < 0);
   unsigned spatial = tex->coord_components - tex->is_array;
   nir_def *position = nir_trim_vector(b, tex->src[coord].src.ssa, spatial);
   nir_def *dx = nir_ddx(b, position), *dy = nir_ddy(b, position);
   int bias = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   if (bias >= 0) {
      nir_def *scale = nir_fexp2(b, tex->src[bias].src.ssa);
      dx = nir_fmul(b, dx, scale);
      dy = nir_fmul(b, dy, scale);
      nir_tex_instr_remove_src(tex, bias);
   }
   tex->op = nir_texop_txd;
   nir_tex_instr_add_src(tex, nir_tex_src_ddx, dx);
   nir_tex_instr_add_src(tex, nir_tex_src_ddy, dy);
   return true;
}

static bool
apple9_lower_texel_fetch(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op == nir_texop_txf_ms && tex->sampler_dim == GLSL_SAMPLER_DIM_MS) {
      /* Input-attachment lowering can retain an explicit zero LOD.
       * Multisample images have only one level and the native fetch has no
       * LOD operand.
       */
      int lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      if (lod >= 0) {
         if (!nir_src_is_const(tex->src[lod].src) ||
             nir_src_as_uint(tex->src[lod].src) != 0)
            return false;
         nir_tex_instr_remove_src(tex, lod);
      }
      b->cursor = nir_before_instr(instr);
      int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      nir_def *xyz = tex->src[coord].src.ssa;
      nir_def *sample = nir_steal_tex_src(tex, nir_tex_src_ms_index);
      nir_def *layer = tex->is_array ? nir_channel(b, xyz, 2) : nir_imm_int(b, 0);
      /* Full-width X/Y are followed by a 12-bit layer and sample index in
       * bits 12..13 of the third publication word. The fourth word is unused. */
      coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      nir_src_rewrite(&tex->src[coord].src,
         nir_vec4(b, nir_channel(b, xyz, 0), nir_channel(b, xyz, 1),
                     nir_ior(b, layer, nir_ishl_imm(b, sample, 12)),
                     nir_imm_int(b, 0)));
      tex->coord_components = 4;
      tex->sampler_index = APPLE9_FETCH_SAMPLER;
      return true;
   }
   if (tex->op != nir_texop_txf || tex->is_shadow ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_3D))
      return false;
   int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   int lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (coord < 0 || lod < 0)
      return false;
   /* The read instruction consumes integer spatial coordinates. It uses a
    * private sampler descriptor, just as the common AGX texel-fetch path does. */
   tex->sampler_index = APPLE9_FETCH_SAMPLER;
   return true;
}

/* Texel fetches outside the image read the border. The fetch sampler
 * clamps coordinates to it, but hardware clamps the level, layer and sample
 * instead; move such fetches out of bounds explicitly. This precedes the
 * native packing of layers and samples.
 *
 * Internal meta shaders (e.g. vk_meta_resolve_image2) guarantee valid
 * level/layer/sample indices by construction, and constant-0 indices are
 * always in-bounds for valid views while null descriptors bind the zero page
 * with hardware 0000 swizzle (returning 0 without clamping).
 */
static bool
apple9_bound_texel_fetch(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if ((tex->op != nir_texop_txf && tex->op != nir_texop_txf_ms) ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_BUF || tex->texture_index >= 32 ||
       (tex->backend_flags & AGX_APPLE9_TEXTURE_FETCH_BOUNDED))
      return false;
   if (b->shader->info.internal) {
      tex->backend_flags |= AGX_APPLE9_TEXTURE_FETCH_BOUNDED;
      return false;
   }
   int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord < 0)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *xyz = tex->src[coord].src.ssa;
   nir_def *x = NULL;
   nir_def *oob = NULL;
   bool changed = false;

   /* Lazily materialize x and oob only when a check is emitted so the
    * constant-0 fast path leaves the NIR instruction stream untouched. */
#define APPLE9_INIT_FETCH_CLIP()                                               \
   do {                                                                        \
      if (!x) {                                                                \
         x = nir_channel(b, xyz, 0);                                           \
         oob = nir_imm_int(b, -1);                                             \
      }                                                                        \
   } while (0)

   /* Multisample images have one level; their fetch keeps a literal zero
    * LOD, if any.
    */
   int lod = tex->op == nir_texop_txf ? nir_tex_instr_src_index(tex, nir_tex_src_lod)
                                      : -1;
   if (lod >= 0) {
      nir_def *level = tex->src[lod].src.ssa;
      nir_scalar s_lod = nir_scalar_resolved(level, 0);
      if (!nir_scalar_is_const(s_lod) || nir_scalar_as_uint(s_lod) != 0) {
         APPLE9_INIT_FETCH_CLIP();
         nir_def *ok = nir_ult(b, level, agx_apple9_texture_info(b, tex, 3));
         nir_src_rewrite(&tex->src[lod].src,
                         nir_bcsel(b, ok, level, nir_imm_int(b, 0)));
         x = nir_bcsel(b, ok, x, oob);
         changed = true;
      }
   }
   if (tex->is_array) {
      unsigned layer_comp = tex->coord_components - 1;
      nir_scalar s_layer = nir_scalar_resolved(xyz, layer_comp);
      if (!nir_scalar_is_const(s_layer) || nir_scalar_as_uint(s_layer) != 0) {
         APPLE9_INIT_FETCH_CLIP();
         nir_def *layer = nir_channel(b, xyz, layer_comp);
         nir_def *ok = nir_ult(b, layer, agx_apple9_texture_info(b, tex, 2));
         if (nir_scalar_is_const(s_layer) && !tex->texture_non_uniform) {
            nir_def *mask = nir_bcsel(b, ok, nir_imm_int(b, 0), oob);
            x = nir_ior(b, x, mask);
         } else {
            x = nir_bcsel(b, ok, x, oob);
         }
         changed = true;
      }
   }
   int ms = nir_tex_instr_src_index(tex, nir_tex_src_ms_index);
   if (ms >= 0) {
      nir_def *sample = tex->src[ms].src.ssa;
      nir_scalar s_ms = nir_scalar_resolved(sample, 0);
      if (!nir_scalar_is_const(s_ms) || nir_scalar_as_uint(s_ms) != 0) {
         APPLE9_INIT_FETCH_CLIP();
         nir_def *ok = nir_ult(b, sample, agx_apple9_texture_info(b, tex, 4));
         if (nir_scalar_is_const(s_ms) && !tex->texture_non_uniform) {
            nir_def *mask = nir_bcsel(b, ok, nir_imm_int(b, 0), oob);
            x = nir_ior(b, x, mask);
         } else {
            x = nir_bcsel(b, ok, x, oob);
         }
         changed = true;
      }
   }
#undef APPLE9_INIT_FETCH_CLIP
   if (changed)
      nir_src_rewrite(&tex->src[coord].src, nir_vector_insert_imm(b, xyz, x, 0));
   tex->backend_flags |= AGX_APPLE9_TEXTURE_FETCH_BOUNDED;
   return changed;
}

static bool
apple9_lower_texture_queries_and_layers(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->texture_index >= 32)
      return false;
   b->cursor = nir_before_instr(instr);
   if (tex->op == nir_texop_txs || tex->op == nir_texop_query_levels ||
       tex->op == nir_texop_texture_samples) {
      nir_def *result;
      if (tex->op == nir_texop_txs) {
         int src = nir_tex_instr_src_index(tex, nir_tex_src_lod);
         nir_def *lod = src < 0 ? nir_imm_int(b, 0) : tex->src[src].src.ssa;
         lod = nir_umin(b, lod, nir_imm_int(b, 31));
         nir_def *size[3];
         for (unsigned c = 0; c < tex->def.num_components; ++c) {
            bool layer = tex->is_array && c + 1 == tex->def.num_components;
            size[c] = agx_apple9_texture_info(b, tex, layer ? 2 : c);
            if (!layer && tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
               size[c] = nir_umax(b, nir_ushr(b, size[c], lod), nir_imm_int(b, 1));
         }
         result = nir_vec(b, size, tex->def.num_components);
      } else
         result = agx_apple9_texture_info(b, tex,
                                      tex->op == nir_texop_query_levels ? 3 : 4);
      /* A null view has no levels, and its size and sample queries return 0
       * (Vulkan's null descriptors). Buffer metadata has no level count. */
      if (tex->op != nir_texop_query_levels &&
          tex->sampler_dim != GLSL_SAMPLER_DIM_BUF) {
         nir_def *null = nir_ieq_imm(b, agx_apple9_texture_info(b, tex, 3), 0);
         result = nir_bcsel(b, null, nir_imm_zero(b, result->num_components, 32),
                            result);
      }
      nir_def_rewrite_uses(&tex->def, result);
      nir_instr_remove(instr);
      return true;
   }
   if (tex->is_array && tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE &&
       tex->op != nir_texop_lod) {
      int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      if (coord < 0)
         return false;
      nir_def *xyzw = tex->src[coord].src.ssa;
      nir_def *layer = nir_f2u32(b, nir_fmax(b,
         nir_fround_even(b, nir_channel(b, xyzw, 3)), nir_imm_float(b, 0)));
      nir_def *cubes = agx_apple9_texture_info(b, tex, 2);
      layer = nir_umin(b, layer, nir_iadd_imm(b, cubes, -1));
      nir_src_rewrite(&tex->src[coord].src,
         nir_vec4(b, nir_channel(b, xyzw, 0), nir_channel(b, xyzw, 1),
                  nir_channel(b, xyzw, 2), layer));
      return true;
   }
   if (tex->is_array && tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
       tex->op != nir_texop_txf && tex->op != nir_texop_lod) {
      int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      if (coord < 0)
         return false;
      nir_def *xyz = tex->src[coord].src.ssa;
      nir_def *layer = nir_f2u32(b, nir_fmax(b,
         nir_fround_even(b, nir_channel(b, xyz, 2)), nir_imm_float(b, 0)));
      layer = nir_umin(b, layer,
         nir_iadd_imm(b, agx_apple9_texture_info(b, tex, 2), -1));
      nir_src_rewrite(&tex->src[coord].src,
         nir_vec3(b, nir_channel(b, xyz, 0), nir_channel(b, xyz, 1), layer));
      return true;
   }
   return false;
}

static bool
apple9_lower_sampler_bias(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
       tex->op != nir_texop_txd && tex->op != nir_texop_txl)
      return false;
   if (tex->sampler_index >= AGX_APPLE9_SAMPLER_BIAS_COUNT)
      return false; /* Rejected by texture binding validation. */
   /* Descriptor-addressed samplers have their bias applied upstream, and
    * the offset lowering's levels already include it. */
   if (nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0 ||
       (tex->backend_flags & AGX_APPLE9_TEXTURE_BIASED_LEVEL))
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *bias = nir_load_ubo(b, 1, 32,
      nir_imm_int(b, AGX_APPLE9_GRAPHICS_SYSVAL_BINDING),
      nir_imm_int(b, AGX_APPLE9_SAMPLER_BIAS_OFFSET + tex->sampler_index * 4),
      .align_mul = 4, .range = 4);
   if (tex->op == nir_texop_txd) {
      nir_def *scale = nir_fexp2(b, bias);
      for (unsigned i = 0; i < tex->num_srcs; ++i) {
         if (tex->src[i].src_type == nir_tex_src_ddx ||
             tex->src[i].src_type == nir_tex_src_ddy)
            nir_src_rewrite(&tex->src[i].src,
               nir_fmul(b, tex->src[i].src.ssa, scale));
      }
   } else if (tex->op == nir_texop_tex) {
      tex->op = nir_texop_txb;
      nir_tex_instr_add_src(tex, nir_tex_src_bias, bias);
   } else {
      int idx = nir_tex_instr_src_index(tex, tex->op == nir_texop_txl
                                              ? nir_tex_src_lod : nir_tex_src_bias);
      nir_src_rewrite(&tex->src[idx].src,
         nir_fadd(b, tex->src[idx].src.ssa, bias));
   }
   return true;
}

/* Selection encodes an implicit sample only in its two-coordinate form; the
 * volume, cube, array and comparison operands exist on the explicit forms.
 * Table-addressed samplers became txb in apple9_lower_sampler_bias; give
 * descriptor-addressed ones, and late implicit queries, the same zero-bias
 * form. */
static bool
apple9_lower_implicit_volume_tex(nir_builder *b, nir_instr *instr,
                                 UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_tex ||
       (tex->coord_components < 3 && !tex->is_array && !tex->is_shadow) ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && tex->is_array) ||
       nir_tex_instr_src_index(tex, nir_tex_src_backend2) >= 0)
      return false;
   b->cursor = nir_before_instr(instr);
   tex->op = nir_texop_txb;
   nir_tex_instr_add_src(tex, nir_tex_src_bias, nir_imm_float(b, 0));
   return true;
}


/* The biased cube-array compare form is not yet decoded, and misreads
 * the comparison. Take derivatives of the direction and let the common
 * cube-gradient lowering select an explicit LOD instead. */
static bool
apple9_lower_shadow_cube_array_implicit_lod(nir_builder *b, nir_instr *instr,
                                            UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE || !tex->is_array ||
       !tex->is_shadow ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txb) ||
       b->shader->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord < 0)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *dir = nir_trim_vector(b, tex->src[coord].src.ssa, 3);
   nir_def *ddx = nir_ddx(b, dir), *ddy = nir_ddy(b, dir);
   int bias = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   if (bias >= 0) {
      nir_def *scale = nir_fexp2(b, tex->src[bias].src.ssa);
      ddx = nir_fmul(b, ddx, scale);
      ddy = nir_fmul(b, ddy, scale);
      nir_tex_instr_remove_src(tex, bias);
   }
   nir_tex_instr_add_src(tex, nir_tex_src_ddx, ddx);
   nir_tex_instr_add_src(tex, nir_tex_src_ddy, ddy);
   tex->op = nir_texop_txd;
   return true;
}

/* Texel fetches below the integer part of an image view's minimum LOD are
 * out of bounds. Such fetches use an out-of-range level, which the fetch
 * bounds check then rejects.
 */
static bool
apple9_lower_fetch_min_lod(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_txf && tex->op != nir_texop_txf_ms)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);
   if (!min_lod)
      return false;
   if (tex->op == nir_texop_txf_ms) {
      /* Multisample images have a single level. */
      int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      nir_def *xyz = tex->src[coord].src.ssa;
      nir_def *x = nir_bcsel(b, nir_fge_imm(b, nir_f2f32(b, min_lod), 1.0),
                             nir_imm_intN_t(b, -1, xyz->bit_size),
                             nir_channel(b, xyz, 0));
      nir_src_rewrite(&tex->src[coord].src, nir_vector_insert_imm(b, xyz, x, 0));
      return true;
   }
   int lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *level = lod >= 0 ? nir_u2u32(b, tex->src[lod].src.ssa)
                             : nir_imm_int(b, 0);
   nir_def *min_level = nir_f2u32(b, nir_ffloor(b, nir_f2f32(b, min_lod)));
   level = nir_bcsel(b, nir_uge(b, level, min_level), level,
                     nir_imm_int(b, ~0));
   if (lod >= 0)
      nir_src_rewrite(&tex->src[lod].src, level);
   else
      nir_tex_instr_add_src(tex, nir_tex_src_lod, level);
   return true;
}

/* Hardware min_lod_clamp encodes signed Q6 in either the low 12 bits of word 3
 * (2D/3D/Cube/Depth2D biased or implicit, 3D grad) or bits 16..27 alongside
 * an array layer / cube-array index (2D/2D-array grad, 2D-array, Cube-array,
 * Depth2D-array). Unsupported combinations fall back to explicit LOD. */
static bool
apple9_lower_min_lod(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (nir_tex_instr_src_index(tex, nir_tex_src_min_lod) < 0)
      return false;

   b->cursor = nir_before_instr(instr);
   const bool native_grad = apple9_native_min_lod_grad(tex);
   const bool native_sample = apple9_native_min_lod_sample(tex, b->shader->info.stage);
   if (native_grad || native_sample) {
      const bool cube_as_array =
         !!(tex->backend_flags & AGX_APPLE9_TEXTURE_CUBE_AS_ARRAY);
      /* 2D (0x0804 / 0x02c1) and 2D-array (0x040c / 0x03c1) use the biased
       * form for implicit samples; 3D, Cube, Cube-array, Depth2D, and
       * Depth2D-array have dedicated implicit min_lod encodings. */
      if (native_sample && tex->op == nir_texop_tex && !tex->is_shadow &&
          (tex->sampler_dim == GLSL_SAMPLER_DIM_2D || cube_as_array)) {
         nir_tex_instr_add_src(tex, nir_tex_src_bias, nir_imm_float(b, 0.0f));
         tex->op = nir_texop_txb;
      }
      nir_def *min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);
      uint32_t fp_math_ctrl = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_fp_no_fast_math;
      nir_def *clamped = nir_fmin(b, nir_fmax(b, min_lod, nir_imm_float(b, 0.0f)),
                                  nir_imm_float(b, 2047.0f / 64.0f));
      nir_def *fixed = nir_f2u32(b, nir_ffloor(b, nir_fmul_imm(b, clamped, 64.0f)));
      b->fp_math_ctrl = fp_math_ctrl;
      /* Q6 min_lod occupies bits 16..27 (word 3, or word 2 for 2D-array txb)
       * in every native mode except non-array biased samples (2D 0x0804/0x02c1,
       * 3D 0x2190/0x02d9, Depth2D 0x0824/0x02e1), where bias takes bits 16..27
       * and min_lod occupies bits 0..11. Account for table-addressed implicit
       * samples that apple9_lower_sampler_bias() will later rewrite to txb so
       * min_lod does not collide with the bias field. */
      const bool will_become_txb =
         native_sample && tex->op == nir_texop_tex &&
         nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) < 0 &&
         !(tex->backend_flags & AGX_APPLE9_TEXTURE_BIASED_LEVEL) &&
         tex->sampler_index < AGX_APPLE9_SAMPLER_BIAS_COUNT;
      const bool final_txb = (tex->op == nir_texop_txb) || will_become_txb;
      bool shift_high =
         native_grad || !final_txb || tex->is_array || cube_as_array ||
         tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
      nir_tex_instr_add_src(tex, nir_tex_src_backend2,
                            shift_high ? nir_ishl_imm(b, fixed, 16) : fixed);
      return true;
   }
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txb)
      return false;

   nir_def *lod = nir_get_texture_lod(b, tex);
   nir_def *bias = nir_steal_tex_src(tex, nir_tex_src_bias);
   if (bias)
      lod = nir_fadd(b, lod, nir_f2fN(b, bias, lod->bit_size));
   nir_def *min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);
   lod = nir_fmax(b, lod, nir_f2fN(b, min_lod, lod->bit_size));
   nir_tex_instr_add_src(tex, nir_tex_src_lod, lod);
   tex->op = nir_texop_txl;
   return true;
}

/* External (EGLImage) textures are ordinary 2D views, as on Apple8. */
static bool
apple9_lower_external(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_EXTERNAL)
      return false;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   return true;
}

void
apple9_lower_textures(nir_shader *nir)
{
   nir_shader_instructions_pass(nir, apple9_lower_external,
                                nir_metadata_all, NULL);
   nir_lower_samplers(nir);
   nir_shader_instructions_pass(nir, apple9_lower_fetch_min_lod,
                                nir_metadata_control_flow, NULL);
   agx_nir_legalize_apple9_texture_sources(nir);
   /* Gradients must follow projection. Common NIR lowering also projects
    * shadow comparators and leaves array layers unchanged. */
   const nir_lower_tex_options projection = {.lower_txp = ~0u};
   nir_lower_tex(nir, &projection);
   nir_shader_instructions_pass(nir, apple9_lower_compute_lod_query,
                                nir_metadata_control_flow, NULL);
   const nir_lower_tex_options tex_options = {
      .lower_1d = true,
      .lower_rect = true, .lower_rect_offset = true,
      .lower_invalid_implicit_lod = true,
      .lower_txf_offset = true,
      .lower_txd_cube_map = true,
      .lower_txd_clamp = true,
   };
   nir_shader_instructions_pass(nir, apple9_lower_implicit_gradients,
                                nir_metadata_control_flow, NULL);
   nir_shader_instructions_pass(nir, apple9_lower_rectangle,
                                nir_metadata_control_flow, NULL);
   nir_shader_instructions_pass(nir, apple9_lower_shadow_cube_array_implicit_lod,
                                nir_metadata_control_flow, NULL);
   nir_shader_instructions_pass(nir, apple9_lower_min_lod,
                                nir_metadata_control_flow, NULL);
   nir_lower_tex(nir, &tex_options);
   /* Native texel offsets need a measured offset form for the sample's final
    * form; lower any other offset with runtime sampler state, never fail. */
   bool fallback = false;
   nir_shader_instructions_pass(nir, apple9_flag_unencodable_offsets,
                                nir_metadata_all, &fallback);
   if (fallback) {
      /* Format-qualified custom borders are handled directly by the hardware
       * sampler descriptor (AGX_BORDER_COLOUR_CUSTOM), so sample_border()
       * returns the swizzled custom border without any shader lowering. */
      const char *offset_reason = NULL;
      agx_nir_lower_apple9_texture_offsets(nir, &offset_reason);
   }
   nir_shader_instructions_pass(nir, apple9_lower_buffer_texture,
                                nir_metadata_none, NULL);
   nir_shader_instructions_pass(nir, apple9_bound_texel_fetch,
                                nir_metadata_control_flow, NULL);
   nir_shader_instructions_pass(nir, apple9_lower_texel_fetch,
                                nir_metadata_control_flow, NULL);
   nir_shader_instructions_pass(nir, apple9_lower_texture_queries_and_layers,
                                nir_metadata_control_flow, NULL);
   nir_shader_instructions_pass(nir, apple9_lower_texture_lod_query,
                                nir_metadata_control_flow, NULL);
   nir_shader_instructions_pass(nir, apple9_lower_sampler_bias,
                                nir_metadata_control_flow, NULL);
   nir_shader_instructions_pass(nir, apple9_lower_implicit_volume_tex,
                                nir_metadata_control_flow, NULL);
   agx_nir_lower_apple9_texture_lod(nir);
}
