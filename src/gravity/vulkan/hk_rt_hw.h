/*
 * Copyright 2026 Gravity Linux contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Apple10 (M5 / G17G) native hardware ray-tracing runtime, callback dispatch
 * table, clean-room clique callbacks, and NIR emission helpers.
 */

#ifndef HK_RT_HW_H
#define HK_RT_HW_H

#include <stdbool.h>
#include <stdint.h>
#include "drm-uapi/asahi_drm.h"
#include "vulkan/vulkan_core.h"

struct agx_bo;
struct agx_device;
struct hk_device;
struct nir_builder;
struct nir_def;
struct nir_variable;

/* On-chip RT local RAM (sp=2) layout per hardware ray slot (ray_slot = sr[0xea]):
 *   0x008000 + ray_slot * 64   : Primary hardware ray record (64 B)
 *   0x614000 + ray_slot * 64   : Extended hit/tmin/flags bank (64 B)
 *   0x644000 + ray_slot * 256  : On-chip candidate bank (4 x 64 B)
 */
#define HK_RT_HW_RAY_BASE      0x00008000u
#define HK_RT_HW_HIT_BASE      0x00614000u
#define HK_RT_HW_CAND_BASE     0x00644000u
#define HK_RT_HW_MAX_CANDS     4u
#define HK_RT_HW_CAND_STRIDE   64u

/* Offsets within HK_RT_HW_HIT_BASE + ray_slot * 64: */
#define HK_RT_HW_HIT_STATUS    0u   /* bit0=hit_tri, bit1=frontface, bit2=tri_idx, bit3=opaque, bit4=overflow */
#define HK_RT_HW_HIT_T         4u
#define HK_RT_HW_HIT_BARY_U    8u
#define HK_RT_HW_HIT_BARY_V    12u
#define HK_RT_HW_HIT_LEAF_LO   16u
#define HK_RT_HW_HIT_LEAF_HI   20u
#define HK_RT_HW_HIT_CAND_CNT  24u
#define HK_RT_HW_HIT_TMIN      28u
#define HK_RT_HW_HIT_VK_FLAGS  32u
#define HK_RT_HW_HIT_OBJ_OX    36u
#define HK_RT_HW_HIT_OBJ_DX    40u
#define HK_RT_HW_HIT_OBJ_OY    44u
#define HK_RT_HW_HIT_OBJ_DY    48u
#define HK_RT_HW_HIT_OBJ_OZ    52u
#define HK_RT_HW_HIT_OBJ_DZ    56u
#define HK_RT_HW_HIT_LOCK      60u  /* per-ray_slot lockstep winner election */

#define HK_RT_HW_STATUS_HIT_TRI  (1u << 0)
#define HK_RT_HW_STATUS_FRONT    (1u << 1)
#define HK_RT_HW_STATUS_TRI_B    (1u << 2)
#define HK_RT_HW_STATUS_OPAQUE   (1u << 3)
#define HK_RT_HW_STATUS_OVERFLOW (1u << 4)
#define HK_RT_HW_VK_FLAG_INSTANCED    (1u << 31)
#define HK_RT_HW_VK_FLAG_NEED_OBJ_RAY (1u << 30)
#define HK_RT_HW_VK_FLAG_STATUS_ONLY  (1u << 29)
#define HK_RT_HW_VK_FLAGS_MASK        0x1fffffffu

/* Offsets within each 64-byte candidate entry in HK_RT_HW_CAND_BASE
 * (4 entries x 64 B = 256 B per ray_slot): */
#define HK_RT_HW_CAND_TYPE     0u   /* bit0=is_box(1)/tri(0), bit1=front, bit2=tri_b, bit3=opaque */
#define HK_RT_HW_CAND_T        4u
#define HK_RT_HW_CAND_BARY_U   8u
#define HK_RT_HW_CAND_BARY_V   12u
#define HK_RT_HW_CAND_LEAF_LO  16u
#define HK_RT_HW_CAND_LEAF_HI  20u
#define HK_RT_HW_CAND_OBJ_OX   24u
#define HK_RT_HW_CAND_OBJ_OY   28u
#define HK_RT_HW_CAND_OBJ_OZ   32u
#define HK_RT_HW_CAND_OBJ_DX   36u
#define HK_RT_HW_CAND_OBJ_DY   40u
#define HK_RT_HW_CAND_OBJ_DZ   44u

/* Layout within tables_bo (256 KiB): */
#define HK_RT_HW_OFF_TA        0x0000u
#define HK_RT_HW_OFF_TB        0x1000u
#define HK_RT_HW_OFF_TC        0x2000u
#define HK_RT_HW_OFF_TD        0x3000u
#define HK_RT_HW_OFF_TE_UNUSED 0x4000u
#define HK_RT_HW_OFF_TF        0x5000u
#define HK_RT_HW_OFF_TG        0x6000u
#define HK_RT_HW_OFF_TH0       0x7000u
#define HK_RT_HW_OFF_TH1       0x8000u
#define HK_RT_HW_OFF_TI        0x9000u
#define HK_RT_HW_OFF_CB_TABLE  0xb000u
#define HK_RT_HW_OFF_IFT_OBJ   0x20000u
#define HK_RT_HW_OFF_IFT_SLOTS (HK_RT_HW_OFF_IFT_OBJ + 0x140u)

/* Hardware RT sizing presets (live-verified on Apple M5 G17G). */
#define HK_RT_HW_R_NONINST     0x00000070u
#define HK_RT_HW_U_NONINST     40u
#define HK_RT_HW_E_NONINST     0u
#define HK_RT_HW_BASE_NONINST  0x00308000u
#define HK_RT_HW_TOTAL_NONINST 0x00708000u

#define HK_RT_HW_R_INST        0x000000e8u
#define HK_RT_HW_U_INST        72u
#define HK_RT_HW_E_INST        8u
#define HK_RT_HW_BASE_INST     0x005d8000u
#define HK_RT_HW_TOTAL_INST    0x00708000u

struct hk_rt_hw {
   bool enabled;
   struct agx_bo *tables_bo;
   struct agx_bo *code_bo;
   uint64_t tables_va;
   uint64_t ift_slots_va;
   uint64_t cb_table_va;
   uint64_t cb_lib_va;
   uint64_t default_stub_va;
};

struct hk_rt_hw_trace_result {
   struct nir_def *status;    /* u32 HK_RT_HW_STATUS_* */
   struct nir_def *hit_t;     /* f32 */
   struct nir_def *bary_u;    /* f32 */
   struct nir_def *bary_v;    /* f32 */
   struct nir_def *leaf_va;   /* u64 */
   struct nir_def *cand_cnt;  /* u32 */
   struct nir_def *obj_orig;  /* f32x3 */
   struct nir_def *obj_dir;   /* f32x3 */
   struct nir_def *ray_slot;  /* u32 */
};

VkResult hk_rt_hw_init(struct hk_device *dev);
void hk_rt_hw_finish(struct hk_device *dev);
bool hk_rt_hw_supported(const struct agx_device *agx_dev);
bool hk_rt_hw_available(const struct hk_device *dev);
void hk_rt_hw_fill_drm_rt(const struct hk_device *dev, bool instanced,
                          struct drm_asahi_compute_rt *out);

/* NIR helpers for user compute / RT pipeline shaders. */
void hk_nir_emit_rt_hw_config(struct nir_builder *b, bool instanced);
struct nir_def *hk_nir_rt_hw_claim_te(struct nir_builder *b,
                                      struct nir_def *as_va,
                                      struct nir_variable *claimed_as);
/* Readback flags for hk_nir_emit_rt_hw_trace(). */
#define HK_RT_HW_READ_T_BARY_LEAF (1u << 0)
#define HK_RT_HW_READ_CAND_CNT    (1u << 1)
#define HK_RT_HW_READ_OBJ_RAY     (1u << 2)
#define HK_RT_HW_READ_ALL         (HK_RT_HW_READ_T_BARY_LEAF | HK_RT_HW_READ_CAND_CNT | HK_RT_HW_READ_OBJ_RAY)

struct hk_rt_hw_trace_result
hk_nir_emit_rt_hw_trace(struct nir_builder *b, bool instanced,
                        struct nir_def *vk_ray_flags,
                        struct nir_def *cull_mask, struct nir_def *orig,
                        struct nir_def *tmin, struct nir_def *dir,
                        struct nir_def *tmax, bool use_ift,
                        uint32_t read_mask);
void hk_nir_read_rt_hw_cand(struct nir_builder *b, struct nir_def *ray_slot,
                            struct nir_def *cand_idx,
                            struct nir_def **out_type, struct nir_def **out_t,
                            struct nir_def **out_bary_u,
                            struct nir_def **out_bary_v,
                            struct nir_def **out_leaf_va,
                            struct nir_def **out_obj_orig,
                            struct nir_def **out_obj_dir);

#endif /* HK_RT_HW_H */
