/*
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */
#include "gravity/lib/agx_hw.h"
#include "compiler/libcl/libcl.h"
#include "libagx_intrinsics.h"

uint32_t
libagx_twiddle_coordinates(ushort2 coord, uint16_t tile_w_px,
                           uint16_t tile_h_px, uint32_t aligned_width_px)
{
   /* Modulo by the tile width/height to get the offsets within the tile */
   ushort2 tile_mask_vec = (ushort2)(tile_w_px - 1, tile_h_px - 1);
   uint32_t tile_mask = upsample(tile_mask_vec.y, tile_mask_vec.x);
   uint32_t coord_xy = upsample(coord.y, coord.x);
   ushort2 offs_px = as_ushort2(coord_xy & tile_mask);
   uint32_t offset_within_tile_px = nir_interleave(offs_px.x, offs_px.y);

   /* Get the coordinates of the corner of the tile */
   ushort2 tile_px = as_ushort2(coord_xy & ~tile_mask);

   /* tile row start (px) =
    *   (y // tile height) * (# of tiles/row) * (# of pix/tile) =
    *   align_down(y, tile height) * width_tl * tile width
    */
   uint32_t tile_row_start_px = tile_px.y * aligned_width_px;

   /* tile column start (px) =
    *   (x // tile width) * (# of pix/tile) =
    *   align_down(x, tile width) * tile height
    */
   uint32_t tile_col_start_px = tile_px.x * tile_h_px;

   return tile_row_start_px + tile_col_start_px + offset_within_tile_px;
}

uint64_t
libagx_image_texel_address(constant const struct agx_image_addr_info *d,
                           uint4 coord, uint sample_idx,
                           uint bytes_per_sample_B, bool is_1d, bool is_msaa,
                           bool is_layered, bool return_index)
{
   /* Linear images use an explicit byte stride instead of Morton tiles. */
   if (!is_msaa && d->is_linear) {
      uint64_t offset_B = (uint64_t)coord.x * bytes_per_sample_B;
      if (!is_1d)
         offset_B += (uint64_t)coord.y * d->stride_B;
      if (is_layered)
         offset_B += (uint64_t)coord[is_1d ? 1 : 2] * d->layer_stride_B;
      return return_index ? offset_B / bytes_per_sample_B : d->base + offset_B;
   }

   uint total_px;
   if (is_1d) {
      total_px = coord.x;
   } else {
      total_px = libagx_twiddle_coordinates(convert_ushort2(coord.xy),
                                            d->tile_w_px, d->tile_h_px,
                                            d->stride_B);
   }

   uint samples_log2 = is_msaa ? d->samples_log2 : 0;

   if (is_layered) {
      total_px += coord[is_1d ? 1 : 2] *
                  ((d->layer_stride_B / bytes_per_sample_B) >> samples_log2);
   }

   uint total_sa = (total_px << samples_log2) + sample_idx;

   if (return_index)
      return total_sa;
   else
      return d->base + (uint64_t)total_sa * bytes_per_sample_B;
}
