/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct nir_shader;

bool agx_nir_lower_sink_address(struct nir_shader *shader);
bool agx_nir_lower_accurate_frcp(struct nir_shader *s);
bool agx_nir_lower_frag_sidefx(struct nir_shader *s);

bool agx_nir_lower_texture_early(struct nir_shader *s, bool support_lod_bias,
                                 bool software_buffer_bounds);
bool agx_nir_lower_images(struct nir_shader *s);
bool agx_nir_lower_cooperative_matrix(struct nir_shader *s);
bool agx_nir_lower_bfloat16(struct nir_shader *s);

#ifdef __cplusplus
}
#endif
