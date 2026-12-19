/*
 * Copyright 2026 The Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef AGX_APPLE9_IR_H
#define AGX_APPLE9_IR_H

#include <assert.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/list.h"
#include "util/u_dynarray.h"

#include "agx_apple9_machine.h"
#include "agx_compile_error.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AGX_APPLE9_VREG_INVALID UINT32_MAX
#define AGX_APPLE9_PHYS_INVALID UINT8_MAX
#define AGX_APPLE9_MAX_VIR_SRCS 16
#define A9_INLINE_SRCS 4u

enum a9_loc_kind {
   A9_LOC_NONE    = 0, /* unused / no destination / unset phi pred */
   A9_LOC_SSA     = 1, /* pre-RA SSA virtual register ID (0..value_count-1) */
   A9_LOC_GPR     = 2, /* physical 32-bit GPR 0..95 (half-reg 0..191 ready) */
   A9_LOC_PUB     = 3, /* physical publication/coord register cr0..cr255 */
   A9_LOC_UNIFORM = 4, /* uniform register word u0..u255 */
   A9_LOC_IMM     = 5, /* inline 32-bit immediate (minifloat / u8 / u5) */
};

/* Compact 8-byte tagged source operand (zero implicit padding). */
struct a9_src {
   uint32_t value;      /* SSA ID, 32-bit imm, or GPR/PUB/UNIFORM index */
   uint8_t  kind;       /* enum a9_loc_kind */
   uint8_t  abs    : 1; /* floating |x| (applied before neg) */
   uint8_t  neg    : 1; /* floating -x */
   uint8_t  half   : 1; /* 16-bit half read */
   uint8_t  hi     : 1; /* high 16-bit half (rNh / uMh) */
   uint8_t  sext   : 1; /* sign-extend 16-bit int / signed saturating add */
   uint8_t  kill   : 1; /* last use / hardware discard */
   uint8_t  retain : 1; /* shared tuple lane; never discard at this use */
   uint8_t  cache  : 1; /* keep GPR in Apple9 per-thread register cache */
   uint8_t  abi_reg;    /* VIR_ABI_RETURN: 0 = unpinned live-out, reg+1 = fixed physical GPR */
   uint8_t  _pad1;
};
static_assert(sizeof(struct a9_src) == 8, "a9_src must stay 8 bytes");

/* Compact 8-byte tagged destination operand (zero implicit padding). */
struct a9_dst {
   uint32_t value;      /* SSA base ID, or physical GPR/PUB/UNIFORM base */
   uint8_t  kind;       /* enum a9_loc_kind: NONE, SSA, GPR, PUB, UNIFORM */
   uint8_t  comps;      /* 0..16 contiguous components */
   uint8_t  dead_mask;  /* bit c = component c is dead */
   uint8_t  half   : 1; /* 16-bit half destination */
   uint8_t  hi     : 1; /* high 16-bit half (rNh) */
   uint8_t  is_pub : 1; /* pre-RA: SSA dest lives in publication bank */
   uint8_t  cache  : 1; /* register-cache write hint (e.g. MMA D.cache) */
   uint8_t  _pad   : 4;
};
static_assert(sizeof(struct a9_dst) == 8, "a9_dst must stay 8 bytes");

static inline struct a9_src
a9_src_none(void)
{
   return (struct a9_src){ .kind = A9_LOC_NONE };
}

static inline struct a9_src
a9_ssa(uint32_t v)
{
   return (struct a9_src){ .value = v, .kind = A9_LOC_SSA };
}

static inline struct a9_src
a9_abi_src(uint32_t v, unsigned phys_gpr)
{
   assert(phys_gpr < AGX_MAX_GPR_COUNT);
   return (struct a9_src){
      .value = v,
      .kind = A9_LOC_SSA,
      .abi_reg = (uint8_t)(phys_gpr + 1u),
   };
}

static inline struct a9_src
a9_gpr(unsigned r)
{
   return (struct a9_src){ .value = r, .kind = A9_LOC_GPR, .cache = 1u };
}

static inline struct a9_src
a9_gpr_half(unsigned r, bool hi)
{
   return (struct a9_src){
      .value = r,
      .kind = A9_LOC_GPR,
      .half = 1u,
      .hi = (uint8_t)(hi ? 1u : 0u),
      .cache = 1u,
   };
}

static inline unsigned
a9_hreg(unsigned r, bool hi)
{
   return (r << 1) | (hi ? 1u : 0u);
}

static inline unsigned
a9_hreg_gpr(unsigned h)
{
   return h >> 1;
}

static inline bool
a9_hreg_hi(unsigned h)
{
   return (h & 1u) != 0;
}

static inline struct a9_src
a9_pub(unsigned p)
{
   return (struct a9_src){ .value = p, .kind = A9_LOC_PUB };
}

static inline struct a9_src
a9_uni(unsigned u)
{
   return (struct a9_src){ .value = u, .kind = A9_LOC_UNIFORM };
}

static inline struct a9_src
a9_imm(uint32_t v)
{
   return (struct a9_src){ .value = v, .kind = A9_LOC_IMM };
}

static inline struct a9_src
a9_neg(struct a9_src s)
{
   s.neg ^= 1u;
   return s;
}

static inline struct a9_src
a9_abs(struct a9_src s)
{
   s.abs = 1u;
   s.neg = 0u;
   return s;
}

static inline struct a9_src
a9_kill(struct a9_src s)
{
   s.kill = 1u;
   s.cache = 0u;
   return s;
}

static inline struct a9_src
a9_nocache(struct a9_src s)
{
   s.cache = 0u;
   return s;
}

static inline struct a9_dst
a9_dst_none(void)
{
   return (struct a9_dst){ .kind = A9_LOC_NONE };
}

static inline struct a9_dst
a9_dst_ssa(uint32_t v, uint8_t comps)
{
   return (struct a9_dst){ .value = v, .kind = A9_LOC_SSA, .comps = comps };
}

static inline struct a9_dst
a9_dst_gpr(unsigned r, uint8_t comps)
{
   return (struct a9_dst){ .value = r, .kind = A9_LOC_GPR, .comps = comps };
}

static inline struct a9_dst
a9_dst_gpr_half(unsigned r, bool hi)
{
   return (struct a9_dst){
      .value = r,
      .kind = A9_LOC_GPR,
      .comps = 1u,
      .half = 1u,
      .hi = (uint8_t)(hi ? 1u : 0u),
   };
}

static inline struct a9_dst
a9_dst_pub(unsigned p, uint8_t comps)
{
   return (struct a9_dst){
      .value = p,
      .kind = A9_LOC_PUB,
      .comps = comps,
      .is_pub = 1u,
   };
}

static inline bool
a9_src_is_ssa(struct a9_src s)
{
   return s.kind == A9_LOC_SSA;
}

static inline bool
a9_src_is_gpr(struct a9_src s)
{
   return s.kind == A9_LOC_GPR;
}

static inline bool
a9_src_is_pub(struct a9_src s)
{
   return s.kind == A9_LOC_PUB;
}

static inline bool
a9_src_is_reg(struct a9_src s)
{
   return s.kind == A9_LOC_SSA || s.kind == A9_LOC_GPR || s.kind == A9_LOC_PUB;
}

static inline bool
a9_src_is_inline(struct a9_src s)
{
   return s.kind == A9_LOC_UNIFORM || s.kind == A9_LOC_IMM;
}

static inline bool
a9_dst_valid(struct a9_dst d)
{
   return d.kind != A9_LOC_NONE;
}

static inline bool
a9_dst_is_ssa(struct a9_dst d)
{
   return d.kind == A9_LOC_SSA;
}

static inline bool
a9_dst_is_gpr(struct a9_dst d)
{
   return d.kind == A9_LOC_GPR;
}

static inline bool
a9_dst_is_phys(struct a9_dst d)
{
   return d.kind == A9_LOC_GPR || d.kind == A9_LOC_PUB;
}

static inline bool
a9_dst_is_pub(struct a9_dst d)
{
   return d.kind == A9_LOC_PUB || (d.kind == A9_LOC_SSA && d.is_pub);
}
/*
 * A deliberately small semantic IR for the first real Apple9 compiler.
 *
 * Values are scalar 32-bit SSA virtual registers.  Consecutive values may be
 * grouped into an adjacent physical-register tuple by an explicit COLLECT
 * pseudo.  Encoding selection is explicit before allocation, so physical-
 * register constraints come from the Apple9 machine table instead of being
 * implicit in byte templates.
 */
enum agx_apple9_vir_opcode {
   AGX_APPLE9_VIR_IMM,
   AGX_APPLE9_VIR_GET_SR,
   AGX_APPLE9_VIR_DEVICE_LOAD,
   AGX_APPLE9_VIR_PUBLICATION_TUPLE,
   AGX_APPLE9_VIR_TEXTURE_SAMPLE,
   AGX_APPLE9_VIR_IMAGE_STORE,
   AGX_APPLE9_VIR_BLOCK_IMAGE_STORE,
   AGX_APPLE9_VIR_BIT_COUNT,
   AGX_APPLE9_VIR_UFIND_MSB,
   AGX_APPLE9_VIR_BIT_REVERSE,
   AGX_APPLE9_VIR_U2F32,
   AGX_APPLE9_VIR_I2F32,
   AGX_APPLE9_VIR_F2I32,
   AGX_APPLE9_VIR_F2U32,
   /* Direct integer-to-FP16 and FP32-to-narrow-integer conversions. Results
    * occupy the low 16-bit half of a 32-bit SSA register. */
   AGX_APPLE9_VIR_U2F16,
   AGX_APPLE9_VIR_I2F16,
   AGX_APPLE9_VIR_U16_2F16,
   AGX_APPLE9_VIR_I16_2F16,
   AGX_APPLE9_VIR_F2I16,
   AGX_APPLE9_VIR_F2U16,
   AGX_APPLE9_VIR_F2I8,
   AGX_APPLE9_VIR_F2U8,
   /* Native binary16 and bfloat16 pack pseudos. Values occupy 32-bit SSA registers. */
   AGX_APPLE9_VIR_PACK_2X16,
   AGX_APPLE9_VIR_PACK_HALF_2X16,
   AGX_APPLE9_VIR_PACK_BFLOAT_2X16,
   AGX_APPLE9_VIR_PACK_UNORM_2X16,
   AGX_APPLE9_VIR_PACK_UNORM_4X8,
   AGX_APPLE9_VIR_PACK_SNORM_2X16,
   AGX_APPLE9_VIR_PACK_SNORM_4X8,
   AGX_APPLE9_VIR_PACK_SRGB_4X8,
   /* Three or four FP32 channels to one packed word; immediate is an
    * enum agx_apple9_pack_format. */
   AGX_APPLE9_VIR_PACK_FORMAT,
   /* immediate selects the low (0) or high (1) half of the source. */
   AGX_APPLE9_VIR_UNPACK_HALF,
   /* Two normalized components to FP32. Mode plus input half in immediate. */
   AGX_APPLE9_VIR_UNPACK_NORM,
   AGX_APPLE9_VIR_IADD,
   AGX_APPLE9_VIR_ISUB,
   AGX_APPLE9_VIR_IMAD,
   /* Full 32x32 product, low word followed by high word. immediate is signed. */
   AGX_APPLE9_VIR_IMUL_WIDE,
   AGX_APPLE9_VIR_IAND,
   AGX_APPLE9_VIR_IANDN,
   AGX_APPLE9_VIR_IOR,
   AGX_APPLE9_VIR_IXOR,
   /* immediate selects a 32-bit uniform word; IOR has one GPR source. */
   AGX_APPLE9_VIR_IOR_UNIFORM,
   AGX_APPLE9_VIR_STORE_UNIFORM,
   AGX_APPLE9_VIR_ISHR,
   AGX_APPLE9_VIR_USHR,
   AGX_APPLE9_VIR_ISHL,
   /* Funnel shift right: ((uint64_t)src0 << 32 | src1) >> src2. */
   AGX_APPLE9_VIR_EXTR,
   AGX_APPLE9_VIR_IMIN,
   AGX_APPLE9_VIR_IMAX,
   AGX_APPLE9_VIR_UMIN,
   AGX_APPLE9_VIR_UMAX,
   /* Binary16 arithmetic in the low half of a word-allocated SSA value.
    * The high half of a narrow result is undefined until explicitly extended. */
   AGX_APPLE9_VIR_HADD,
   AGX_APPLE9_VIR_HSUB,
   AGX_APPLE9_VIR_HMUL,
   AGX_APPLE9_VIR_HFMA,
   AGX_APPLE9_VIR_HMIN,
   AGX_APPLE9_VIR_HMAX,
   AGX_APPLE9_VIR_HRCP,
   AGX_APPLE9_VIR_HRCP_F32,
   AGX_APPLE9_VIR_HRSQ,
   /* FP16 input, FP32 factor; paired with a mixed multiply for sqrt. */
   AGX_APPLE9_VIR_HSQRT_FACTOR,
   /* FP32 source 0 times FP16 source 1, rounded to FP16. */
   AGX_APPLE9_VIR_HMUL_MIXED,
   AGX_APPLE9_VIR_HEXP2,
   AGX_APPLE9_VIR_HLOG2,
   AGX_APPLE9_VIR_HFLOOR,
   AGX_APPLE9_VIR_HCEIL,
   AGX_APPLE9_VIR_HTRUNC,
   AGX_APPLE9_VIR_HROUND_EVEN,
   AGX_APPLE9_VIR_FADD,
   AGX_APPLE9_VIR_FSUB,
   AGX_APPLE9_VIR_FMUL,
   AGX_APPLE9_VIR_FMUL_PROJECT,
   AGX_APPLE9_VIR_FADD_IMM,
   AGX_APPLE9_VIR_FMUL_IMM,
   AGX_APPLE9_VIR_FSAT,
   AGX_APPLE9_VIR_FMIN,
   AGX_APPLE9_VIR_FMAX,
   AGX_APPLE9_VIR_FMA,
   AGX_APPLE9_VIR_CUBE,
   AGX_APPLE9_VIR_FRCP,
   AGX_APPLE9_VIR_FRSQ,
   /* rsqrt-like factor with 1 at signed zero and +infinity. */
   AGX_APPLE9_VIR_FSQRT_FACTOR,
   /* sin(pi*x/2)/x on [-1,1], with limit pi/2 at zero. */
   AGX_APPLE9_VIR_FSIN_FACTOR,
   AGX_APPLE9_VIR_FEXP2,
   AGX_APPLE9_VIR_FLOG2,
   AGX_APPLE9_VIR_FFLOOR,
   AGX_APPLE9_VIR_FCEIL,
   AGX_APPLE9_VIR_FTRUNC,
   AGX_APPLE9_VIR_FROUND_EVEN,
   AGX_APPLE9_VIR_DERIVATIVE,
   AGX_APPLE9_VIR_SELECT,
   AGX_APPLE9_VIR_COLLECT,
   /* Pre-physical SSA RA pseudos: SPLIT extracts scalar SSA lanes from a
    * contiguous tuple, MOV copies an SSA/register/spill value, and SWAP
    * exchanges two registers during parallel-copy lowering. */
   AGX_APPLE9_VIR_SPLIT,
   AGX_APPLE9_VIR_MOV,
   AGX_APPLE9_VIR_SWAP,
   AGX_APPLE9_VIR_PHI,
   AGX_APPLE9_VIR_PREDICATE_COMPARE,
   AGX_APPLE9_VIR_EXEC_MASK_PUSH,
   AGX_APPLE9_VIR_EXEC_MASK_ELSE,
   AGX_APPLE9_VIR_EXEC_MASK_POP,
   AGX_APPLE9_VIR_LOOP_MASK_PUSH,
   AGX_APPLE9_VIR_LOOP_MASK_UPDATE,
   AGX_APPLE9_VIR_LOOP_MASK_POP,
   AGX_APPLE9_VIR_JMP_EXEC_ANY,
   AGX_APPLE9_VIR_JMP_EXEC_NONE,
   AGX_APPLE9_VIR_BREAK_MASK_UNWIND,
   AGX_APPLE9_VIR_INTERPOLATION_POSITION,
   AGX_APPLE9_VIR_ITER,
   AGX_APPLE9_VIR_ITER_FLAT,
   AGX_APPLE9_VIR_VARY_STORE,
   AGX_APPLE9_VIR_COVERAGE,
   AGX_APPLE9_VIR_DEPTH_STORE,
   AGX_APPLE9_VIR_TILE_ACCESS,
   AGX_APPLE9_VIR_TILE_LOAD,
   AGX_APPLE9_VIR_TILE_STORE,
   AGX_APPLE9_VIR_TILE_FENCE,
   AGX_APPLE9_VIR_DEVICE_STORE,
   AGX_APPLE9_VIR_DEVICE_ATOMIC,
   AGX_APPLE9_VIR_DEVICE_ATOMIC_RESULT,
   AGX_APPLE9_VIR_SUBGROUP_BALLOT,
   /* Generalized 1-instruction SIMD & Quad reductions and exclusive scans.
    * immediate encodes enum agx_apple9_subgroup_reduce_op | flags. */
   AGX_APPLE9_VIR_SUBGROUP_REDUCE,
   /* Generalized 10-byte SIMD & Quad shuffles (immediate encodes
    * enum agx_apple9_subgroup_shuffle_mode; src1 is GPR or 5-bit immediate). */
   AGX_APPLE9_VIR_SUBGROUP_SHUFFLE,
   /* 12-byte simd_shuffle_and_fill_down (C7 06): shifts src0 down by src2
    * (GPR or 5-bit immediate), filling upper lanes from src1. */
   AGX_APPLE9_VIR_SUBGROUP_ROTATE,
   /* 12-byte 8x8x8 SIMD-group matrix multiply-accumulate (CF 02 FP32 dst,
    * CF 00 FP16 dst). immediate packs agx_apple9_mma_flags(); src[] packs
    * A (1-2 GPRs), B (1-2 GPRs), and optional C (1-2 GPRs). */
   AGX_APPLE9_VIR_MMA,
   /* Apple10 (G17G) 16x16x16 SIMD-group matrix multiply-accumulate on the
    * neural accelerator. dst is an 8-register 8-aligned tuple; src[] packs
    * A (2 or 4 GPRs, aligned to width), B (2 or 4 GPRs, 4-aligned), and
    * optional C (8 GPRs, 8-aligned, tied in-place to dst when accumulating).
    * Payload lives in u.mma16. */
   AGX_APPLE9_VIR_MMA16,
   /* Apple10 (G17G) hardware ray-tracing unit ops. */
   AGX_APPLE9_VIR_RT_WRITE,
   AGX_APPLE9_VIR_RT_READ,
   AGX_APPLE9_VIR_RT_VOTE_AE,
   AGX_APPLE9_VIR_RT_SYNC,
   AGX_APPLE9_VIR_RT_PUB,
   AGX_APPLE9_VIR_RT_STEP_READ,
   AGX_APPLE9_VIR_RT_VOTE_AF,
   AGX_APPLE9_VIR_WORKGROUP_BARRIER,
   AGX_APPLE9_VIR_DEVICE_FENCE,
   AGX_APPLE9_VIR_HALT,
   AGX_APPLE9_VIR_SHARED_LOAD,
   AGX_APPLE9_VIR_SHARED_ATOMIC,
   AGX_APPLE9_VIR_SHARED_STORE,
   AGX_APPLE9_VIR_LOCAL_STORE,
   AGX_APPLE9_VIR_PRIVATE_LOAD,
   AGX_APPLE9_VIR_PRIVATE_STORE,
   AGX_APPLE9_VIR_SPILL_STORE,
   AGX_APPLE9_VIR_SPILL_LOAD,
   /* Standalone scoreboard wait; immediate is the slot mask. */
   AGX_APPLE9_VIR_WAIT,
   /* Side-effecting mesh-engine operations. CONTROL reads/clears src0's
    * selected primitive-count halfword; src1 is the provisional B input.
    * CONTROL preserves src1's selected B halfword. The A source and scalar
    * submit source conservatively clobber their allocated words, independently
    * of the scalar release=0 encoding.
    * SUBMIT_CHANNEL consumes the adjacent (selector, local offset) tuple.
    * They are never ordinary ALU, even if their explicit inputs are constant. */
   AGX_APPLE9_VIR_MESH_CONTROL,
   AGX_APPLE9_VIR_MESH_SUBMIT_SCALAR,
   AGX_APPLE9_VIR_MESH_SUBMIT_CHANNEL,
   /* A closed, call-site-specialized leaf region. Until allocation, logical
    * execution order is CALL, callee instructions, RETURN, RESUME, continuation.
    * All callee defs therefore interfere with caller values live across it.
    * Layout moves the callee through RETURN out of line and assigns CALL's
    * branch_target. RESUME restores the converged 16-lane caller mask.
    * No hidden GPR clobber is assumed; that remains a hardware promotion gate.
    * Nested calls, escaping callee SSA and divergent callers are unsupported. */
   AGX_APPLE9_VIR_OBJECT_CALL,
   AGX_APPLE9_VIR_OBJECT_RETURN,
   AGX_APPLE9_VIR_OBJECT_RESUME,
   /* Lane 0/1/2 publishes X/Y/Z from its allocated publication word. */
   AGX_APPLE9_VIR_OBJECT_GRID_EXPORT,
   /* Linked prolog/epilog stage ABI: ENTRY_REG is a zero-byte pseudo defining
    * a value preloaded in physical GPR `immediate` on shader entry; ABI_RETURN
    * exports `live_out[]` into `live_out_reg[]` and returns (convention 0). */
   AGX_APPLE9_VIR_ENTRY_REG,
   AGX_APPLE9_VIR_ABI_RETURN,
   /* Post-RA single-instruction hardware ops lowered from multi-instruction
    * pseudos by agx_apple9_expand_pseudos(). */
   AGX_APPLE9_VIR_PACK_NORM_PART,
   AGX_APPLE9_VIR_HALF_CONV,
   AGX_APPLE9_VIR_BF2_PART,
   AGX_APPLE9_VIR_BFFMA_PART,
   AGX_APPLE9_VIR_ZERO_HI16,
   AGX_APPLE9_VIR_PUB_MOV,
};

enum agx_apple9_half_conv_flags {
   AGX_APPLE9_HALF_CONV_WIDEN  = 1u << 0,
   AGX_APPLE9_HALF_CONV_BFLOAT = 1u << 1,
   AGX_APPLE9_HALF_CONV_DST_HI = 1u << 2,
   AGX_APPLE9_HALF_CONV_SRC_HI = 1u << 3,
};

enum {
   AGX_APPLE9_BF2_ADD = 0,
   AGX_APPLE9_BF2_SUB = 1,
   AGX_APPLE9_BF2_MUL = 2,
};

enum agx_apple9_pub_layout {
   AGX_APPLE9_PUB_LAYOUT_NONE = 0,
   AGX_APPLE9_PUB_LAYOUT_SINGLE,
   AGX_APPLE9_PUB_LAYOUT_PAIR,
   AGX_APPLE9_PUB_LAYOUT_BLOCK_STORE,
   AGX_APPLE9_PUB_LAYOUT_BLOCK_STORE_EXTENDED,
   AGX_APPLE9_PUB_LAYOUT_IMAGE_WRITE,
   AGX_APPLE9_PUB_LAYOUT_IMAGE_WRITE_16,
   AGX_APPLE9_PUB_LAYOUT_IMAGE_WRITE_2D,
   AGX_APPLE9_PUB_LAYOUT_TEXTURE_COORDS,
   AGX_APPLE9_PUB_LAYOUT_TEXTURE_COORDS_MOV,
   AGX_APPLE9_PUB_LAYOUT_TEXTURE_LOD,
   AGX_APPLE9_PUB_LAYOUT_TEXTURE_VOLUME,
   AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD,
   AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD_ARRAY,
   AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD_VOLUME,
   AGX_APPLE9_PUB_LAYOUT_TEXTURE_GRAD_VOLUME_MIN_LOD,
   AGX_APPLE9_PUB_LAYOUT_COUNT,
};

struct agx_apple9_pub_layout_info {
   uint8_t count;
   uint8_t comps;
   uint8_t max_base;
   uint8_t align;
   uint8_t skip_at;
   uint8_t skip_len;
   uint8_t compact_bound;
   bool is_tex;
   bool rotate;
};

const struct agx_apple9_pub_layout_info *
agx_apple9_pub_layout_info(enum agx_apple9_pub_layout layout);

enum agx_apple9_texture_form {
   AGX_APPLE9_TEX_FORM_SAMPLE = 0,
   AGX_APPLE9_TEX_FORM_LOD = 1,
   AGX_APPLE9_TEX_FORM_GRAD = 2,
};

enum agx_apple9_pub_mov_flags {
   AGX_APPLE9_PUB_MOV_NORMAL          = 0u,
   AGX_APPLE9_PUB_MOV_PAIR_LANE_MAJOR = 1u,
   AGX_APPLE9_PUB_MOV_PAIR_SPLIT      = 2u,
   AGX_APPLE9_PUB_MOV_BLOCK_STORE     = 3u,
   AGX_APPLE9_PUB_MOV_MODE_MASK       = 3u,
};

enum agx_apple9_vir_kind {
   AGX_APPLE9_VIR_KIND_PSEUDO = 0,
   AGX_APPLE9_VIR_KIND_FIXED_FORM,
   AGX_APPLE9_VIR_KIND_FAMILY,
   AGX_APPLE9_VIR_KIND_CUSTOM,
};

enum agx_apple9_vir_family {
   AGX_APPLE9_VIR_FAMILY_NONE = 0,
   AGX_APPLE9_VIR_FAMILY_FIXED_BYTES,
   AGX_APPLE9_VIR_FAMILY_I2F,
   AGX_APPLE9_VIR_FAMILY_F2I,
   AGX_APPLE9_VIR_FAMILY_FSPECIAL,
   AGX_APPLE9_VIR_FAMILY_MINMAX,
   AGX_APPLE9_VIR_FAMILY_BIT_UNARY,
   AGX_APPLE9_VIR_FAMILY_HALF_ALU,
   AGX_APPLE9_VIR_FAMILY_FLOAT2,
   AGX_APPLE9_VIR_FAMILY_IADD,
   AGX_APPLE9_VIR_FAMILY_LOGIC,
   AGX_APPLE9_VIR_FAMILY_SHIFT,
};

enum agx_apple9_vir_prop {
   AGX_APPLE9_VIR_PROP_PURE_ALU             = 1u << 0,
   AGX_APPLE9_VIR_PROP_PURE_ALU_MULTI_DEST  = 1u << 1,
   AGX_APPLE9_VIR_PROP_SATURATABLE          = 1u << 2,
   AGX_APPLE9_VIR_PROP_SPECIAL_UNIFORM      = 1u << 3,
   AGX_APPLE9_VIR_PROP_OPT_BARRIER          = 1u << 4,
   AGX_APPLE9_VIR_PROP_CONTROL_SIDE_EFFECT  = 1u << 5,
   AGX_APPLE9_VIR_PROP_COMMUTATIVE          = 1u << 6,
   AGX_APPLE9_VIR_PROP_INT_ADD_SAT          = 1u << 7,
   AGX_APPLE9_VIR_PROP_OPT_UNIFORM_INLINE   = 1u << 8,
   AGX_APPLE9_VIR_PROP_INLINE_DUAL_UNIFORM  = 1u << 9,
   AGX_APPLE9_VIR_PROP_FP16_HALF_SRC        = 1u << 10,
   AGX_APPLE9_VIR_PROP_INT_HALF_SRC         = 1u << 11,
   AGX_APPLE9_VIR_PROP_NO_DEST                   = 1u << 12,
   AGX_APPLE9_VIR_PROP_HALF_OP                   = 1u << 13,
   AGX_APPLE9_VIR_PROP_REQUIRES_PRIOR_COMPLETION = 1u << 14,
   AGX_APPLE9_VIR_PROP_SPLIT_RESULT              = 1u << 15,
   AGX_APPLE9_VIR_PROP_INT_IMMEDIATE             = 1u << 16,
   AGX_APPLE9_VIR_PROP_ASYNC_PRODUCER            = 1u << 17,
   AGX_APPLE9_VIR_PROP_MULTI_COMP_DEST           = 1u << 18,
   AGX_APPLE9_VIR_PROP_READS_SOURCES_AT_ISSUE    = 1u << 19,
   AGX_APPLE9_VIR_PROP_SHARES_SLOT               = 1u << 20,
   AGX_APPLE9_VIR_PROP_REUSE_KILLED_MULTI        = 1u << 21,
   AGX_APPLE9_VIR_PROP_MASKED_WRITEBACK          = 1u << 22,
   AGX_APPLE9_VIR_PROP_AFTER_LOGICAL_END         = 1u << 23,
   AGX_APPLE9_VIR_PROP_LOOP_CONTROL              = 1u << 24,
};

#define AGX_APPLE9_VIR_ARITY_VARIABLE 0xffu

struct agx_apple9_vir_opcode_info {
   const char *name;
   enum agx_apple9_vir_kind kind;
   enum agx_apple9_vir_family family;
   enum agx_apple9_dependency_layout dependency_layout;
   uint8_t family_index;
   uint8_t arity;
   uint8_t inline_uniform_mask;
   uint8_t inline_immediate_mask;
   uint8_t half_src_mask;
   uint8_t half_src_hi_mask;
   uint8_t half_src_sext_mask;
   uint8_t wide_float_imm_mask;
   uint8_t clobber_src_mask;
   uint8_t fixed_producer_slot;
   uint8_t completion_class;
   uint8_t prior_completion_exempt;
   uint32_t props;
};

unsigned agx_apple9_vir_opcode_count(void);
const struct agx_apple9_vir_opcode_info *
agx_apple9_vir_opcode_info(enum agx_apple9_vir_opcode op);

static inline bool
agx_apple9_vir_opcode_has_prop(enum agx_apple9_vir_opcode op,
                               enum agx_apple9_vir_prop prop)
{
   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info(op);
   return info && !!(info->props & prop);
}

static inline bool
agx_apple9_vir_is_commutative(enum agx_apple9_vir_opcode op)
{
   return agx_apple9_vir_opcode_has_prop(op, AGX_APPLE9_VIR_PROP_COMMUTATIVE);
}

/* Reserve r0..r7 below the linked stage ABI window so spilling (r0..r4) never
 * collides with preloaded entry registers or exported return registers. */
#define AGX_APPLE9_ABI_REG_BASE 8
#define AGX_APPLE9_MAX_ABI_REGS 64
/* VIR_ABI_RETURN immediate flag for synthetic live-out sinks (removed during
 * physical lowering without emitting a hardware RETURN). */
#define AGX_APPLE9_ABI_RETURN_KEEP_LIVE 1u

/* Workgroup execution barrier forms (VIR_WORKGROUP_BARRIER immediate). */
enum agx_apple9_workgroup_barrier_mode {
   /* Workgroup execution + threadgroup memory barrier (0x0961). */
   AGX_APPLE9_WORKGROUP_BARRIER_SHARED = 0,
   /* Workgroup execution-only barrier, omitting TG-mem bit 0x20 (0x0941). */
   AGX_APPLE9_WORKGROUP_BARRIER_NONE = 1,
   /* Core-local workgroup execution + device memory barrier (0x0885). */
   AGX_APPLE9_WORKGROUP_BARRIER_DEVICE = 2,
};

/* The object-grid form is not an API workgroup barrier. */
enum agx_apple9_fence_mode {
   AGX_APPLE9_FENCE_DEVICE = 0,
   AGX_APPLE9_FENCE_RASTER_ORDER = 1,
   AGX_APPLE9_FENCE_OBJECT_GRID = 2,
   /* The device fence with acquire semantics: same encoding, but device
    * reads issued before it must have completed when it executes. */
   AGX_APPLE9_FENCE_DEVICE_ACQUIRE = 3,
   /* Wait on image-write scoreboard slots and drain PBE writes to memory. */
   AGX_APPLE9_FENCE_IMAGE_WRITE = 4,
   /* Invalidate the texture cache so subsequent texture loads observe memory. */
   AGX_APPLE9_FENCE_TEX_INVALIDATE = 5,
   /* Fragment-stage PBE drain (07 <mask>4 64 50 06 00). */
   AGX_APPLE9_FENCE_IMAGE_WRITE_FS = 6,
   /* Workgroup-scope texture barrier drain (0x0e51) and invalidate (0x0ed1). */
   AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP = 7,
   AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP = 8,
   /* Workgroup-scope texture fence without rendezvous (0x0e50 / 0x0ed0). */
   AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP_MEM = 9,
   AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP_MEM = 10,
   /* Zero-byte compiler scheduling/ordering barrier (subgroup/WG mem-only). */
   AGX_APPLE9_FENCE_COMPILER_BARRIER = 11,
   /* Apple10 (G17G): device memory fence requiring full prior producer drain. */
   AGX_APPLE9_FENCE_DEVICE_G17G = 12,
   /* Apple10 (G17G): texture cache writeback+invalidate + seq_cst device fence. */
   AGX_APPLE9_FENCE_TEXTURE = 13,
};

enum agx_apple9_unpack_norm_mode {
   AGX_APPLE9_UNPACK_SRGB8 = 1,
   AGX_APPLE9_UNPACK_SNORM16 = 2,
   AGX_APPLE9_UNPACK_SNORM8 = 3,
   AGX_APPLE9_UNPACK_UNORM16 = 4,
   AGX_APPLE9_UNPACK_SRGB8_LINEAR = 5,
   AGX_APPLE9_UNPACK_UNORM8 = 6,
};
#define AGX_APPLE9_UNPACK_HIGH_HALF (1u << 8)
#define AGX_APPLE9_UNPACK_F16       (1u << 9)

/* Shared native five-bit operation selector used by the device and
 * threadgroup atomic families.  The current compiler emits the independently
 * hardware-validated per-lane device form. */
enum agx_apple9_atomic_op {
   AGX_APPLE9_ATOMIC_ADD = 0x10,
   AGX_APPLE9_ATOMIC_AND = 0x11,
   AGX_APPLE9_ATOMIC_CMPXCHG = 0x12,
   AGX_APPLE9_ATOMIC_FADD = 0x13,
   AGX_APPLE9_ATOMIC_SMAX = 0x14,
   AGX_APPLE9_ATOMIC_SMIN = 0x15,
   AGX_APPLE9_ATOMIC_OR = 0x16,
   AGX_APPLE9_ATOMIC_SUB = 0x1b,
   AGX_APPLE9_ATOMIC_UMAX = 0x1c,
   AGX_APPLE9_ATOMIC_UMIN = 0x1d,
   AGX_APPLE9_ATOMIC_XCHG = 0x1e,
   AGX_APPLE9_ATOMIC_XOR = 0x1f,
};

enum agx_apple9_predicate_condition {
   AGX_APPLE9_PREDICATE_FGT = 0x02,
   AGX_APPLE9_PREDICATE_FLT = 0x03,
   AGX_APPLE9_PREDICATE_UGT = 0x04,
   AGX_APPLE9_PREDICATE_ULT = 0x05,
   AGX_APPLE9_PREDICATE_IGT = 0x06,
   AGX_APPLE9_PREDICATE_ILT = 0x07,
};

enum agx_apple9_predicate_extended_condition {
   AGX_APPLE9_PREDICATE_EXT_FEQ = 0x00,
   AGX_APPLE9_PREDICATE_EXT_FGE_SEQUENCE = 0x02,
   AGX_APPLE9_PREDICATE_EXT_FLE_SEQUENCE = 0x03,
   AGX_APPLE9_PREDICATE_EXT_IEQ = 0x07,
};

/* The six-entry predicate scratch bank is separate from the implicit
 * execution-mask stack.  PREDICATE_INVERT complements a comparison result;
 * EXEC_MASK_INVERT complements the selected predicate when a push consumes
 * it.  Ordinary nested ifs may therefore reuse bank zero at every depth. */
#define AGX_APPLE9_PREDICATE_BANK_COUNT 6u
#define AGX_APPLE9_PREDICATE_INVERT     (1u << 8)
#define AGX_APPLE9_PREDICATE_BANK_SHIFT 16

enum agx_apple9_predicate_form {
   AGX_APPLE9_PREDICATE_FORM_SHORT = 0,
   AGX_APPLE9_PREDICATE_FORM_EXTENDED,
   AGX_APPLE9_PREDICATE_FORM_LOOP,
};
#define AGX_APPLE9_PREDICATE_BANK_MASK                                        \
   (0x07u << AGX_APPLE9_PREDICATE_BANK_SHIFT)
#define AGX_APPLE9_PREDICATE_BANK(index)                                      \
   ((uint32_t)(index) << AGX_APPLE9_PREDICATE_BANK_SHIFT)

#define AGX_APPLE9_EXEC_MASK_INVERT (1u << 8)
#define AGX_APPLE9_EXEC_MASK_SOURCE(source) (0x01u + 4u * (source))
#define AGX_APPLE9_EXEC_MASK_PREDICATE(bank)                                  \
   AGX_APPLE9_EXEC_MASK_SOURCE(bank)
#define AGX_APPLE9_EXEC_MASK_TRUE  AGX_APPLE9_EXEC_MASK_SOURCE(6)
#define AGX_APPLE9_EXEC_MASK_FALSE AGX_APPLE9_EXEC_MASK_SOURCE(7)

/* LOOP_MASK_UPDATE selects the same predicate bank with 0x02,0x06,0x0a,... .
 * Bit 0x20 is consumer polarity; flipping it together with PREDICATE_INVERT
 * preserves exact loop output. */
#define AGX_APPLE9_LOOP_MASK_INVERT 0x20u
#define AGX_APPLE9_LOOP_MASK_PREDICATE(bank) (0x02u + 4u * (bank))

/* BREAK_MASK_UNWIND packs the number of scopes crossed and the consumed
 * predicate bank into independent bytes. */
#define AGX_APPLE9_BREAK_SCOPE_TAG(immediate)  (((immediate) >> 8) & 0xffu)
#define AGX_APPLE9_BREAK_PREDICATE_BANK(immediate) ((immediate) & 0xffu)
#define AGX_APPLE9_BREAK_IMMEDIATE(scope_tag, predicate_bank)                      \
   (((uint32_t)(scope_tag) << 8) | (uint32_t)(predicate_bank))

enum agx_apple9_select_condition {
   AGX_APPLE9_SELECT_FEQ = 0x00,
   AGX_APPLE9_SELECT_FGT = 0x02,
   AGX_APPLE9_SELECT_FLT = 0x03,
   AGX_APPLE9_SELECT_UGT = 0x04,
   AGX_APPLE9_SELECT_ULT = 0x05,
   AGX_APPLE9_SELECT_IGT = 0x06,
   AGX_APPLE9_SELECT_ILT = 0x07,
};

#define AGX_APPLE9_SELECT_EQUALITY (1u << 8)
/* A logical shift-right immediate is a bitfield extract: immediate bits 0-4
 * hold the offset, bits 8-13 the width (0 keeps every bit above it). */
#define AGX_APPLE9_SHIFT_WIDTH_SHIFT 8

/*
 * Apple9 asynchronous producers publish through a six-entry scoreboard.
 * Slot 0 is the ordinary/materialized GPR path; slots 1--6 are transient
 * completion groups for outstanding asynchronous work.  AUTO is compiler IR only and must be resolved
 * after final instruction scheduling, before packing.
 */
/* Formats of AGX_APPLE9_VIR_PACK_FORMAT (Metal's encodings of our own render
 * pipelines: one instruction per packed colour). */
enum agx_apple9_pack_format {
   AGX_APPLE9_PACK_R11G11B10_FLOAT,
   AGX_APPLE9_PACK_R10G10B10A2_UNORM,
};

enum agx_apple9_scoreboard_slot {
   AGX_APPLE9_SCOREBOARD_SLOT_NONE = 0,
   AGX_APPLE9_SCOREBOARD_SLOT_1 = 1,
   AGX_APPLE9_SCOREBOARD_SLOT_2 = 2,
   AGX_APPLE9_SCOREBOARD_SLOT_3 = 3,
   AGX_APPLE9_SCOREBOARD_SLOT_4 = 4,
   AGX_APPLE9_SCOREBOARD_SLOT_5 = 5,
   AGX_APPLE9_SCOREBOARD_SLOT_6 = 6,
   /* Apple10 hardware slot 6. No standalone wait names it, so only producers
    * whose first consumer waits for it in-line may use it. */
   AGX_APPLE10_SCOREBOARD_SLOT_7 = 7,
   AGX_APPLE9_SCOREBOARD_SLOT_AUTO = 0xff,
};

enum agx_apple9_device_load_flags {
   /* Byte 2 bit 4 marks that another load follows in linear issue order.
    * Native Metal leaves it set across execution-mask transitions. */
   AGX_APPLE9_DEVICE_LOAD_HAS_NEXT = 1u << 1,
};

enum agx_apple9_device_load_index_kind {
   /* Byte 5's low seven bits name a real architectural GPR.  Bit 7 is clear
    * when that SSA value has a later consumer and set when this load is its
    * final consumer.  VIR packing derives the bit from allocator liveness;
    * the raw packer accepts the explicit form for byte-level tests. */
   AGX_APPLE9_DEVICE_LOAD_INDEX_RETAINED_GPR,
   AGX_APPLE9_DEVICE_LOAD_INDEX_LAST_USE_GPR,
   /* Pointer-pair loads without an index: byte 5 is zero and bit 53, set
    * by every indexed form, is clear (Metal's p[k] and struct-member loads). */
   AGX_APPLE9_DEVICE_LOAD_INDEX_NONE,
};

struct agx_apple9_device_load_contract {
   enum agx_apple9_device_load_index_kind index_kind;
   uint8_t flags;
   enum agx_apple9_scoreboard_slot scoreboard_slot;
};

struct agx_apple9_block;

enum agx_apple9_local_index_kind {
   AGX_APPLE9_LOCAL_INDEX_NONE,
   AGX_APPLE9_LOCAL_INDEX_GPR,
};

enum agx_apple9_vir_extra_kind {
   AGX_APPLE9_VIR_EXTRA_NONE = 0,
   AGX_APPLE9_VIR_EXTRA_PRED,
   AGX_APPLE9_VIR_EXTRA_MEM,
   AGX_APPLE9_VIR_EXTRA_TEX,
   AGX_APPLE9_VIR_EXTRA_CF,
   AGX_APPLE9_VIR_EXTRA_UNI,
   AGX_APPLE9_VIR_EXTRA_PUB,
   AGX_APPLE9_VIR_EXTRA_SR,
   AGX_APPLE9_VIR_EXTRA_FENCE,
   AGX_APPLE9_VIR_EXTRA_MMA16,
   AGX_APPLE9_VIR_EXTRA_RT,
};

/* Op-family-specific payload for struct agx_apple9_vir_instr. Only the union
 * arm selected by agx_apple9_vir_extra_kind(I->op) is active; opcodes with
 * AGX_APPLE9_VIR_EXTRA_NONE leave the union zeroed. */
union agx_apple9_vir_extra {
   /* AGX_APPLE9_VIR_EXTRA_PRED (1 byte): AGX_APPLE9_VIR_PREDICATE_COMPARE. */
   struct {
      /* Predicate compare form (enum agx_apple9_predicate_form); stored as
       * full uint8_t so out-of-range values fail validation cleanly. */
      uint8_t form;
   } pred;

   /* AGX_APPLE9_VIR_EXTRA_MEM (12 bytes): DEVICE_{LOAD,STORE,ATOMIC},
    * SHARED_{LOAD,STORE,ATOMIC}, LOCAL_STORE, PRIVATE_{LOAD,STORE}, TILE_LOAD. */
   struct {
      int16_t offset;
      /* Element width in bits (0 defaults to u32; narrow ops use 8 or 16). */
      uint8_t bits;
      /* Number of scalar lanes read or written by a memory instruction. */
      uint8_t components;
      /* Address = base64 + (zero_extend(index32) << index_shift) + offset. */
      uint8_t index_shift;
      /* enum agx_apple9_atomic_op for DEVICE_ATOMIC / SHARED_ATOMIC. */
      uint8_t atomic_op;
      uint8_t tile_sample_mask;
      /* Device-load sequence and index lifetime, independent of completion. */
      uint8_t device_load_flags;
      /* enum agx_apple9_device_load_index_kind for DEVICE_LOAD. */
      uint8_t device_load_index_kind;
      /* enum agx_apple9_local_index_kind for LOCAL_STORE. */
      uint8_t local_index_kind;
      /* Access uses a global 64-bit address rather than a binding. */
      bool global : 1;
      bool atomic_discard : 1;
      /* Apple10 (G17G) setup root load from launch argument table [r2:r3 + offset]. */
      bool setup_table_load : 1;
      uint8_t _pad : 5;
   } mem;

   /* AGX_APPLE9_VIR_EXTRA_TEX (12 bytes): TEXTURE_SAMPLE, IMAGE_STORE,
    * BLOCK_IMAGE_STORE. */
   struct {
      /* Immediate texel offset: signed 4-bit x | y << 4 | z << 8. */
      uint16_t offset;
      uint8_t texture_index;
      uint8_t sampler_index;
      uint8_t dimension;
      /* Texture instruction form (enum agx_apple9_texture_form). */
      uint8_t form;
      /* Logical RGBA channels returned in ascending order (0 = RGBA). */
      uint8_t result_mask;
      /* Element width for IMAGE_STORE (0 defaults to 32; 16 selects 4-word pub). */
      uint8_t image_bits;
      /* Inline UQ4.2 immediate explicit LOD (0..63; full byte for validation). */
      uint8_t imm_lod_uq4_2;
      /* Gather channel index (0..3; full byte for validation). */
      uint8_t gather_component;
      bool shadow : 1;
      bool min_lod : 1;
      bool fetch : 1;
      bool lod_query : 1;
      bool multisampled : 1;
      /* 1x BLOCK_IMAGE_STORE inside MSAA pass: select sample 0 (mode |= 0x40). */
      bool sample_zero : 1;
      bool gather : 1;
      /* Hardware sparse residency return (byte 10 bit 1). */
      bool sparse : 1;
      bool has_offset : 1;
      /* Register-supplied bindless table indices appended as last sources. */
      bool texture_bindless : 1;
      bool sampler_bindless : 1;
      /* Uniform-supplied bindless handles in texture_index / sampler_index. */
      bool texture_uniform_bindless : 1;
      bool sampler_uniform_bindless : 1;
      bool imm_lod : 1;
      /* Texel fetch whose LOD (and level) is the constant 0. */
      bool fetch_lod_zero : 1;
      /* Storage image is writeonly (ACCESS_NON_READABLE): Apple10 may defer texture fence. */
      bool image_write_only : 1;
      uint8_t _pad : 1;
   } tex;

   /* AGX_APPLE9_VIR_EXTRA_CF (8 bytes): JMP_EXEC_ANY, JMP_EXEC_NONE, OBJECT_CALL. */
   struct {
      /* Stable destination identity; byte displacement is computed at packing. */
      struct agx_apple9_block *branch_target;
   } cf;

   /* AGX_APPLE9_VIR_EXTRA_UNI (4 bytes): STORE_UNIFORM fused integer ALU. */
   struct {
      /* enum agx_apple9_vir_opcode (0 = copy, IADD/ISUB/IMAD/IMUL_WIDE). */
      uint16_t op;
      bool is_signed : 1;
      uint8_t _pad : 7;
   } uni;

   /* AGX_APPLE9_VIR_EXTRA_PUB (1 byte): AGX_APPLE9_VIR_PUBLICATION_TUPLE. */
   struct {
      /* enum agx_apple9_pub_layout. */
      uint8_t layout;
   } pub;

   /* AGX_APPLE9_VIR_EXTRA_SR (1 byte): AGX_APPLE9_VIR_GET_SR. */
   struct {
      /* 16-bit 0x04 encoding (false = 32-bit 0x0C encoding). */
      bool is_16bit : 1;
      uint8_t _pad : 7;
   } sr;

   /* AGX_APPLE9_VIR_EXTRA_FENCE (1 byte): TILE_FENCE. */
   struct {
      /* Companion TILE_FENCE(0x300) emitted by BLOCK_IMAGE_STORE. */
      bool block_store : 1;
      uint8_t _pad : 7;
   } fence;

   /* AGX_APPLE9_VIR_EXTRA_MMA16 (3 bytes): AGX_APPLE9_VIR_MMA16. */
   struct {
      /* enum agx_apple10_mma16_type (bf16=0, f16=1, u8=2, s8=3). */
      uint8_t a_type;
      uint8_t b_type;
      /* D = A * B + D (tied in-place to C); otherwise D = A * B. */
      bool accumulate : 1;
      /* Next MMA16 in the same block accumulates into the same D tuple. */
      bool chain : 1;
      uint8_t _pad : 6;
   } mma16;

   /* AGX_APPLE9_VIR_EXTRA_RT (10 bytes): AGX_APPLE9_VIR_RT_WRITE / RT_READ. */
   struct {
      uint8_t gb;        /* base op class (0x00, 0x02, 0x08, 0x22) */
      uint8_t sp;        /* address space (0..3) */
      uint8_t off;       /* byte offset (0..255) */
      uint8_t count;     /* 1..4 32-bit words */
      uint8_t s_unif;    /* uniform index when S_UNIF flag set */
      uint8_t b4_flags;  /* b4_lo | (b4_hi & 0xe0) */
      uint8_t b5_flags;  /* b5_lo (slot/ctrl bits 0..4) */
      uint8_t flags;     /* AGX_APPLE10_RT_FLAG_* */
      uint16_t ext_le;   /* 16-bit LE extension word (reads only) */
   } rt;
};

enum agx_apple10_rt_flags {
   AGX_APPLE10_RT_FLAG_S_UNIF    = 1u << 0,
   AGX_APPLE10_RT_FLAG_X_EN      = 1u << 1,
   AGX_APPLE10_RT_FLAG_B10_6     = 1u << 2,
   AGX_APPLE10_RT_FLAG_SP3_HDR64 = 1u << 3,
   AGX_APPLE10_RT_FLAG_B13_04    = 1u << 4,
   AGX_APPLE10_RT_FLAG_D_HI      = 1u << 5,
   AGX_APPLE10_RT_FLAG_B12_02    = 1u << 6,
   AGX_APPLE10_RT_FLAG_WAIT_SLOT7 = 1u << 7,
};

struct agx_apple9_vir_instr {
   uint16_t op;                       /* enum agx_apple9_vir_opcode */
   uint16_t nr_srcs;                  /* logical source arity (incl. variable PHI) */
   /* Orthogonal per-instruction flags (may combine across op families). */
   /* Clamp the floating result to [0, 1], mapping NaN to positive zero. */
   uint16_t saturate : 1;
   /* Mask transition within a straight-line leaf region rather than a CFG edge. */
   uint16_t local_control : 1;
   /* Physical spill/fill traffic lowered from RA_MEM. */
   uint16_t spill_access : 1;
   /* Parameter publication export (synchronous, no scoreboard slot or wait fold). */
   uint16_t param_export : 1;
   /* Preserve required memory/texture reads even when their SSA results are dead. */
   uint16_t memory_volatile : 1;
   /* Device-coherent / L1-bypass access (memory, image store, texture sample). */
   uint16_t memory_coherent : 1;
   /* Explicit fields of the bounded mesh register forms (MESH_CONTROL / MESH_SUBMIT). */
   uint16_t mesh_control42 : 1;
   uint16_t mesh_release : 1;
   /* For SELECT: true = 9-bit signed minifloat immediates (bit 18 = 0),
    * false = 8-bit integer immediates (bit 18 = 1). */
   uint16_t select_float_immediates : 1;
   /* Half-precision semantic variant for SELECT, PREDICATE_COMPARE, FSAT. */
   uint16_t half_op : 1;
   /* Apple10 VIR_WAIT: register-only load wait (0x07) instead of full drain (0x0f). */
   uint16_t wait_register_only : 1;
   uint16_t _flags_pad : 4;
   /* Scoreboard slot published by an asynchronous producer (NONE or 1..6/AUTO). */
   uint8_t producer_scoreboard_slot;
   /* 6-bit mask of pending scoreboard slots waited on before this instruction
    * issues (bits 0..5 = slots 1..6; 0 = no wait). */
   uint8_t wait_mask;

   struct a9_dst dst;
   struct a9_src srcs[A9_INLINE_SRCS];
   /* Out-of-line source array when nr_srcs > A9_INLINE_SRCS (owns all nr_srcs
    * entries; srcs[] is unused while ext_srcs != NULL). */
   struct a9_src *ext_srcs;

   union agx_apple9_vir_extra u;

   uint32_t immediate;
   /* Transient pass-local instruction index (assigned on demand by passes that
    * need dense per-instruction integer IDs; never maintained across edits). */
   unsigned index;
};

#if UINTPTR_MAX == UINT64_MAX
static_assert(sizeof(union agx_apple9_vir_extra) == 16,
              "agx_apple9_vir_extra must stay 16 bytes");
static_assert(sizeof(struct agx_apple9_vir_instr) == 80,
              "agx_apple9_vir_instr must stay 80 bytes");
#else
static_assert(sizeof(union agx_apple9_vir_extra) <= 16,
              "agx_apple9_vir_extra must stay at most 16 bytes");
static_assert(sizeof(struct agx_apple9_vir_instr) <= 80,
              "agx_apple9_vir_instr must stay at most 80 bytes");
#endif

static inline unsigned
agx_apple9_vir_nr_srcs(const struct agx_apple9_vir_instr *I)
{
   return I->nr_srcs;
}

static inline struct a9_src *
a9_src_ptr(struct agx_apple9_vir_instr *I, unsigned s)
{
   assert(s < I->nr_srcs);
   if (I->ext_srcs)
      return &I->ext_srcs[s];
   assert(s < A9_INLINE_SRCS);
   return &I->srcs[s < A9_INLINE_SRCS ? s : 0];
}

static inline const struct a9_src *
a9_src_cptr(const struct agx_apple9_vir_instr *I, unsigned s)
{
   assert(s < I->nr_srcs);
   if (I->ext_srcs)
      return &I->ext_srcs[s];
   assert(s < A9_INLINE_SRCS);
   return &I->srcs[s < A9_INLINE_SRCS ? s : 0];
}

static inline struct a9_src
a9_src_at(const struct agx_apple9_vir_instr *I, unsigned s)
{
   return *a9_src_cptr(I, s);
}

static inline bool
a9_src_live(const struct agx_apple9_vir_instr *I, unsigned s)
{
   return !a9_src_cptr(I, s)->kill;
}

static inline uint32_t
agx_apple9_vir_src(const struct agx_apple9_vir_instr *I, unsigned s)
{
   const struct a9_src *src = a9_src_cptr(I, s);
   return a9_src_is_ssa(*src) ? src->value : AGX_APPLE9_VREG_INVALID;
}

static inline void
agx_apple9_vir_shrink_srcs(struct agx_apple9_vir_instr *I, uint16_t new_nr_srcs)
{
   assert(new_nr_srcs <= I->nr_srcs);
   if (I->ext_srcs && new_nr_srcs <= A9_INLINE_SRCS) {
      for (unsigned i = 0; i < new_nr_srcs; ++i)
         I->srcs[i] = I->ext_srcs[i];
      for (unsigned i = new_nr_srcs; i < A9_INLINE_SRCS; ++i)
         I->srcs[i] = a9_src_none();
      free(I->ext_srcs);
      I->ext_srcs = NULL;
   }
   I->nr_srcs = new_nr_srcs;
}

static inline bool
agx_apple9_vir_src_killed(const struct agx_apple9_vir_instr *I, unsigned s)
{
   return s < I->nr_srcs && a9_src_cptr(I, s)->kill;
}

static inline void
agx_apple9_vir_set_src_killed(struct agx_apple9_vir_instr *I, unsigned s,
                              bool killed)
{
   assert(s < I->nr_srcs);
   a9_src_ptr(I, s)->kill = killed ? 1u : 0u;
}

static inline bool
a9_instr_has_inline_srcs(const struct agx_apple9_vir_instr *I)
{
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (a9_src_is_inline(*a9_src_cptr(I, s)))
         return true;
   }
   return false;
}

static inline bool
a9_instr_has_src_mods(const struct agx_apple9_vir_instr *I)
{
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      const struct a9_src *src = a9_src_cptr(I, s);
      if (src->abs || src->neg || src->half || src->hi || src->sext)
         return true;
   }
   return false;
}

static inline bool
a9_instr_is_phys_op(const struct agx_apple9_vir_instr *I)
{
   if (I->dst.kind == A9_LOC_GPR)
      return true;
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      if (a9_src_cptr(I, s)->kind == A9_LOC_GPR)
         return true;
   }
   return false;
}

static inline bool
agx_apple9_vir_is_scalar_pub(const struct agx_apple9_vir_instr *I)
{
   return I->op != AGX_APPLE9_VIR_PUBLICATION_TUPLE &&
          I->op != AGX_APPLE9_VIR_PUB_MOV &&
          a9_dst_is_pub(I->dst);
}

static inline bool
agx_apple9_vir_publishes(const struct agx_apple9_vir_instr *I)
{
   return a9_dst_is_pub(I->dst) ||
          I->op == AGX_APPLE9_VIR_PUBLICATION_TUPLE ||
          I->op == AGX_APPLE9_VIR_PUB_MOV;
}

static inline enum agx_apple9_vir_extra_kind
agx_apple9_vir_extra_kind(enum agx_apple9_vir_opcode op)
{
   switch (op) {
   case AGX_APPLE9_VIR_PREDICATE_COMPARE:
      return AGX_APPLE9_VIR_EXTRA_PRED;
   case AGX_APPLE9_VIR_JMP_EXEC_ANY:
   case AGX_APPLE9_VIR_JMP_EXEC_NONE:
   case AGX_APPLE9_VIR_OBJECT_CALL:
      return AGX_APPLE9_VIR_EXTRA_CF;
   case AGX_APPLE9_VIR_STORE_UNIFORM:
      return AGX_APPLE9_VIR_EXTRA_UNI;
   case AGX_APPLE9_VIR_PUBLICATION_TUPLE:
      return AGX_APPLE9_VIR_EXTRA_PUB;
   case AGX_APPLE9_VIR_GET_SR:
      return AGX_APPLE9_VIR_EXTRA_SR;
   case AGX_APPLE9_VIR_TILE_FENCE:
      return AGX_APPLE9_VIR_EXTRA_FENCE;
   case AGX_APPLE9_VIR_MMA16:
      return AGX_APPLE9_VIR_EXTRA_MMA16;
   case AGX_APPLE9_VIR_RT_WRITE:
   case AGX_APPLE9_VIR_RT_READ:
      return AGX_APPLE9_VIR_EXTRA_RT;
   case AGX_APPLE9_VIR_TEXTURE_SAMPLE:
   case AGX_APPLE9_VIR_IMAGE_STORE:
   case AGX_APPLE9_VIR_BLOCK_IMAGE_STORE:
      return AGX_APPLE9_VIR_EXTRA_TEX;
   case AGX_APPLE9_VIR_DEVICE_LOAD:
   case AGX_APPLE9_VIR_DEVICE_STORE:
   case AGX_APPLE9_VIR_DEVICE_ATOMIC:
   case AGX_APPLE9_VIR_SHARED_LOAD:
   case AGX_APPLE9_VIR_SHARED_STORE:
   case AGX_APPLE9_VIR_SHARED_ATOMIC:
   case AGX_APPLE9_VIR_LOCAL_STORE:
   case AGX_APPLE9_VIR_PRIVATE_LOAD:
   case AGX_APPLE9_VIR_PRIVATE_STORE:
   case AGX_APPLE9_VIR_TILE_LOAD:
      return AGX_APPLE9_VIR_EXTRA_MEM;
   default:
      return AGX_APPLE9_VIR_EXTRA_NONE;
   }
}

static inline bool
agx_apple9_vir_has_branch_target(enum agx_apple9_vir_opcode op)
{
   return agx_apple9_vir_extra_kind(op) == AGX_APPLE9_VIR_EXTRA_CF;
}

static inline bool
agx_apple9_vir_is_pseudo(const struct agx_apple9_vir_instr *ins)
{
   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)ins->op);
   return (info && info->kind == AGX_APPLE9_VIR_KIND_PSEUDO) ||
          (ins->op == AGX_APPLE9_VIR_DEVICE_FENCE &&
           ins->immediate == AGX_APPLE9_FENCE_COMPILER_BARRIER);
}

static inline bool
agx_apple9_instr_is_uniform_move(const struct agx_apple9_vir_instr *ins)
{
   return ins->op == AGX_APPLE9_VIR_IOR_UNIFORM && ins->nr_srcs == 0;
}

static inline uint8_t
agx_apple9_slot_mask(unsigned slot)
{
   return (slot >= AGX_APPLE9_SCOREBOARD_SLOT_1 &&
           slot <= AGX_APPLE9_SCOREBOARD_SLOT_6)
             ? (uint8_t)(1u << (slot - 1u))
             : 0u;
}

static inline bool
agx_apple9_texture_sample_is_wide(const struct agx_apple9_vir_instr *ins)
{
   assert(ins->op == AGX_APPLE9_VIR_TEXTURE_SAMPLE);
   const bool has_tex_bindless =
      ins->u.tex.texture_bindless || ins->u.tex.texture_uniform_bindless;
   const unsigned coord = ins->nr_srcs > 0 ? a9_src_cptr(ins, 0)->value : 0u;
   return has_tex_bindless ||
          ins->dst.value + ins->dst.comps > 64u ||
          coord >= 32u;
}

enum agx_apple9_wait_kind {
   AGX_APPLE9_WAIT_NONE = 0,
   AGX_APPLE9_WAIT_INDEX, /* encodes 0 or 1 scoreboard slot inline */
   AGX_APPLE9_WAIT_MASK,  /* encodes any 6-bit scoreboard mask inline */
};

/* Generated from agx_apple9_isa.py (single source of truth with the packer). */
enum agx_apple9_dependency_layout
agx_apple9_instr_dependency_layout_arch(const struct agx_apple9_vir_instr *ins,
                                        enum agx_arch arch);

static inline enum agx_apple9_dependency_layout
agx_apple9_instr_dependency_layout(const struct agx_apple9_vir_instr *ins)
{
   return agx_apple9_instr_dependency_layout_arch(ins, AGX_ARCH_APPLE9);
}

static inline enum agx_apple9_wait_kind
agx_apple9_dependency_layout_wait_kind(enum agx_apple9_dependency_layout layout)
{
   switch (layout) {
   case AGX_APPLE9_DEPENDENCY_NONE:
      return AGX_APPLE9_WAIT_NONE;
   case AGX_APPLE9_DEPENDENCY_INDEX_29_31:
   case AGX_APPLE9_DEPENDENCY_INDEX_39_41:
   case AGX_APPLE9_DEPENDENCY_INDEX_45_47:
   case AGX_APPLE9_DEPENDENCY_INDEX_61_63:
   case AGX_APPLE10_DEPENDENCY_INDEX:
      return AGX_APPLE9_WAIT_INDEX;
   case AGX_APPLE9_DEPENDENCY_MASK_12_17:
   case AGX_APPLE9_DEPENDENCY_MASK_39_41_148_150:
   case AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63:
   case AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79:
   case AGX_APPLE9_DEPENDENCY_MASK_61_63_93_95:
   case AGX_APPLE10_DEPENDENCY_MASK:
      return AGX_APPLE9_WAIT_MASK;
   }
   return AGX_APPLE9_WAIT_NONE;
}

static inline enum agx_apple9_wait_kind
agx_apple9_encodable_wait_kind_arch(const struct agx_apple9_vir_instr *ins,
                                    enum agx_arch arch)
{
   if (agx_apple9_vir_is_pseudo(ins))
      return AGX_APPLE9_WAIT_NONE;
   struct agx_apple9_vir_instr probe = *ins;
   probe.wait_mask = 0x03u;
   if (agx_apple9_dependency_layout_wait_kind(
          agx_apple9_instr_dependency_layout_arch(&probe, arch)) ==
       AGX_APPLE9_WAIT_MASK)
      return AGX_APPLE9_WAIT_MASK;
   probe.wait_mask = 0x01u;
   return agx_apple9_dependency_layout_wait_kind(
      agx_apple9_instr_dependency_layout_arch(&probe, arch));
}

static inline enum agx_apple9_wait_kind
agx_apple9_encodable_wait_kind(const struct agx_apple9_vir_instr *ins)
{
   return agx_apple9_encodable_wait_kind_arch(ins, AGX_ARCH_APPLE9);
}

static inline bool
agx_apple9_instr_requires_prior_completion(
   const struct agx_apple9_vir_instr *ins)
{
   return !agx_apple9_vir_is_pseudo(ins) &&
          agx_apple9_vir_opcode_has_prop(
             (enum agx_apple9_vir_opcode)ins->op,
             AGX_APPLE9_VIR_PROP_REQUIRES_PRIOR_COMPLETION);
}

static inline bool
agx_apple9_vir_after_logical_end(const struct agx_apple9_vir_instr *ins)
{
   return ins && !ins->local_control &&
          agx_apple9_vir_opcode_has_prop((enum agx_apple9_vir_opcode)ins->op,
                                         AGX_APPLE9_VIR_PROP_AFTER_LOGICAL_END);
}

static inline uint8_t
agx_apple9_instr_fixed_producer_slot(const struct agx_apple9_vir_instr *ins)
{
   if (agx_apple9_vir_is_pseudo(ins))
      return 0;
   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)ins->op);
   return info ? info->fixed_producer_slot : 0;
}

static inline bool
agx_apple9_instr_is_async_producer(const struct agx_apple9_vir_instr *ins)
{
   if (a9_dst_is_pub(ins->dst) || agx_apple9_instr_fixed_producer_slot(ins) != 0)
      return true;
   if (ins->op == AGX_APPLE9_VIR_DEVICE_ATOMIC)
      return !ins->u.mem.atomic_discard;
   return agx_apple9_vir_opcode_has_prop((enum agx_apple9_vir_opcode)ins->op,
                                         AGX_APPLE9_VIR_PROP_ASYNC_PRODUCER);
}

static inline bool
agx_apple9_instr_reads_sources_at_issue(const struct agx_apple9_vir_instr *ins)
{
   return a9_dst_is_pub(ins->dst) ||
          agx_apple9_vir_opcode_has_prop(
             (enum agx_apple9_vir_opcode)ins->op,
             AGX_APPLE9_VIR_PROP_READS_SOURCES_AT_ISSUE);
}

static inline bool
agx_apple9_instr_clobbers_src(const struct agx_apple9_vir_instr *ins,
                              unsigned src)
{
   if (agx_apple9_vir_is_pseudo(ins) || src >= 8u)
      return false;
   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)ins->op);
   return info && !!(info->clobber_src_mask & (1u << src));
}

static inline bool
agx_apple9_instr_admits_inline_alu(const struct agx_apple9_vir_instr *ins)
{
   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)ins->op);
   if (!info || (!info->inline_uniform_mask && !info->inline_immediate_mask) ||
       a9_dst_is_pub(ins->dst) || ins->half_op)
      return false;
   if (ins->op == AGX_APPLE9_VIR_PREDICATE_COMPARE &&
       ins->u.pred.form == AGX_APPLE9_PREDICATE_FORM_LOOP)
      return false;
   return true;
}

static inline enum agx_apple9_completion_class
agx_apple9_instr_completion_class(const struct agx_apple9_vir_instr *ins)
{
   if (a9_dst_is_pub(ins->dst))
      return AGX_APPLE9_COMPLETION_PUBLICATION;
   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)ins->op);
   return (info && info->completion_class)
             ? (enum agx_apple9_completion_class)info->completion_class
             : AGX_APPLE9_COMPLETION_OTHER;
}

/* 2D 16-bit image writes pack a 4-word (4-aligned) publication window
 * {x, y, rg, ba}; all other image writes use an 8-word (8-aligned) window. */
static inline unsigned
agx_apple9_image_store_pub_count(const struct agx_apple9_vir_instr *ins)
{
   assert(ins->op == AGX_APPLE9_VIR_IMAGE_STORE);
   return (ins->u.tex.dimension == 0 && ins->u.tex.image_bits == 16) ? 4u : 8u;
}

/* Number of consecutive publication words read by operand `s` of `ins`
 * (1 for ordinary scalar sources and GPR operands). */
static inline unsigned
agx_apple9_src_pub_width(const struct agx_apple9_vir_instr *ins, unsigned s)
{
   struct a9_src src = a9_src_at(ins, s);
   if (s != 0 || src.kind != A9_LOC_PUB)
      return 1;
   switch (ins->op) {
   case AGX_APPLE9_VIR_TEXTURE_SAMPLE:
      if (ins->u.tex.form == AGX_APPLE9_TEX_FORM_GRAD) {
         unsigned dim = ins->u.tex.dimension;
         return (dim == 3 || dim == 1 || dim == 4) ? 16 : 8;
      }
      if (ins->u.tex.form == AGX_APPLE9_TEX_FORM_LOD)
         return 4;
      return (ins->u.tex.dimension == 5 && !ins->u.tex.shadow &&
              ins->nr_srcs == 1u + ins->u.tex.texture_bindless +
                                  ins->u.tex.sampler_bindless)
                ? 1
                : 2;
   case AGX_APPLE9_VIR_IMAGE_STORE:
      return agx_apple9_image_store_pub_count(ins);
   case AGX_APPLE9_VIR_BLOCK_IMAGE_STORE:
      return 4;
   case AGX_APPLE9_VIR_DEPTH_STORE:
      return 2;
   default:
      return 1;
   }
}

bool agx_apple9_vir_alloc_srcs(struct agx_apple9_vir_instr *I, unsigned nr_srcs);
bool agx_apple9_vir_push_src(struct agx_apple9_vir_instr *I, struct a9_src src);
bool agx_apple9_vir_copy_instr(struct agx_apple9_vir_instr *dst,
                               const struct agx_apple9_vir_instr *src);

/* Number of 32-bit GPRs occupied by a memory load/store's data tuple.
 * Packed 16-bit vectors pack two lanes per 32-bit GPR (i16x2 -> 1, i16x4 -> 2). */
static inline unsigned
agx_apple9_mem_data_gprs(const struct agx_apple9_vir_instr *I)
{
   assert(agx_apple9_vir_extra_kind((enum agx_apple9_vir_opcode)I->op) ==
          AGX_APPLE9_VIR_EXTRA_MEM);
   unsigned components = I->u.mem.components ? I->u.mem.components : 1;
   if (I->u.mem.bits == 16 && (components == 2 || components == 4))
      return components / 2;
   return components;
}

static inline bool
agx_apple9_device_load_is_pointer(const struct agx_apple9_vir_instr *I)
{
   return I->op == AGX_APPLE9_VIR_DEVICE_LOAD &&
          I->u.mem.device_load_index_kind == AGX_APPLE9_DEVICE_LOAD_INDEX_NONE &&
          !I->u.mem.setup_table_load;
}

static inline bool
agx_apple9_device_load_is_indirect(const struct agx_apple9_vir_instr *I)
{
   return I->op == AGX_APPLE9_VIR_DEVICE_LOAD &&
          I->u.mem.device_load_index_kind != AGX_APPLE9_DEVICE_LOAD_INDEX_NONE &&
          I->nr_srcs == 3u;
}

static inline bool
agx_apple9_device_store_is_indirect(const struct agx_apple9_vir_instr *I)
{
   return I->op == AGX_APPLE9_VIR_DEVICE_STORE &&
          I->nr_srcs == agx_apple9_mem_data_gprs(I) + 3u;
}

static inline bool
agx_apple9_device_atomic_is_indirect(const struct agx_apple9_vir_instr *I)
{
   if (I->op != AGX_APPLE9_VIR_DEVICE_ATOMIC)
      return false;
   unsigned comps = I->u.mem.components ? I->u.mem.components : 1u;
   return I->nr_srcs == comps + 3u;
}

/* Instruction storage and block identity survive every insertion/removal.
 * Layout links are independent of ownership, allowing forward branch targets. */
struct agx_apple9_block {
   struct agx_apple9_block *next, *prev, *allocated_next;
   struct agx_apple9_vir_program *program;
   struct nir_block *nir; /* Logical CFG, distinct from execution-mask layout. */
   /* A closed NIR call region may contain structured masks selected into this
    * same logical block. Its last NIR block owns the outgoing caller edges. */
   struct nir_block *nir_exit;
   /* Logical SSA CFG built by agx_apple9_vir_build_logical_cfg(). Synthetic
    * loop-mask restoration blocks (!nir && block != program->blocks) have
    * cfg_active == false and carry no logical SSA edges. */
   struct agx_apple9_block *cfg_succs[2];
   struct agx_apple9_block **cfg_preds;
   unsigned num_cfg_preds;
   unsigned cfg_index;
   bool cfg_active;
   bool loop_header;
   struct list_head instructions;
   bool placed;
   unsigned index;
   BITSET_WORD *live_in, *live_out;
   unsigned live_words; /* Allocated size of live_in and live_out. */
   unsigned peak_live_gprs;
   unsigned offset;
};

static inline unsigned
agx_apple9_block_pred_index(const struct agx_apple9_block *block,
                            const struct agx_apple9_block *pred)
{
   for (unsigned i = 0; i < block->num_cfg_preds; ++i) {
      if (block->cfg_preds[i] == pred)
         return i;
   }
   return UINT_MAX;
}

static inline bool
agx_apple9_block_has_pred(const struct agx_apple9_block *block,
                          const struct agx_apple9_block *pred)
{
   return agx_apple9_block_pred_index(block, pred) != UINT_MAX;
}

/* Uses are ordered by machine layout; operand edits must invalidate. Pointers
 * remain valid only until the next analysis rebuild. */
struct agx_apple9_use {
   struct agx_apple9_vir_instr *instruction;
   unsigned source;
   struct agx_apple9_use *next;
};

struct agx_apple9_vir_program {
   enum agx_arch arch;
   struct agx_apple9_block *blocks, *last_block, *current_block;
   struct agx_apple9_block *allocated_blocks;
   struct agx_apple9_use_analysis *use_analysis;
   bool dependencies_finalized;
   unsigned instruction_count;
   unsigned unplaced_instructions;
   unsigned num_cfg_blocks;
   unsigned value_count;
   /* Fragment execution can update depth/stencil without explicit stores. */
   bool fragment_shader;
   enum agx_compile_error error;
   /* Hardware-reserved low GPR prefix (e.g. 4 for G17G setup r0..r3). */
   uint8_t reserved_low_gprs;
   /* Optional explicit GPR cap (0 = full architectural count for arch). */
   uint8_t max_gprs;
   /* Reject spilling instead of emitting scratch spills (e.g. G17G setup). */
   bool no_spill;

   bool reserved_gprs[AGX_MAX_GPR_COUNT];

   unsigned publication_count;
   unsigned peak_live_gprs;
   unsigned max_phys_gpr;
   unsigned private_size; /* NIR private arrays, placed after register spills. */
   unsigned scratch_size; /* Total bytes per invocation, rounded to 16. */
   unsigned spill_slots;
};

static inline const char *
agx_apple9_oom(struct agx_apple9_vir_program *program, const char *message)
{
   program->error = AGX_COMPILE_OOM;
   return message;
}

void agx_apple9_invalidate_uses(struct agx_apple9_vir_program *program);
bool agx_apple9_analyze_uses(struct agx_apple9_vir_program *program);
const struct agx_apple9_vir_instr *agx_apple9_definition(
   const struct agx_apple9_vir_program *program, uint32_t value);
const struct agx_apple9_use *agx_apple9_uses(
   const struct agx_apple9_vir_program *program, uint32_t value);

void agx_apple9_vir_init(struct agx_apple9_vir_program *program);
void agx_apple9_vir_finish(struct agx_apple9_vir_program *program);
/* Deep copy. Logical NIR block pointers are copied as they are. */
bool agx_apple9_vir_clone(struct agx_apple9_vir_program *dst,
                          const struct agx_apple9_vir_program *src);

struct agx_apple9_block *agx_apple9_block_create(struct agx_apple9_vir_program *program);
void agx_apple9_block_begin(struct agx_apple9_vir_program *program,
                          struct agx_apple9_block *block);
/* Build logical SSA CFG (cfg_succs, cfg_preds, num_cfg_preds, cfg_index,
 * cfg_active, loop_header) from NIR block links, pruning unreachable
 * post-infinite-loop edges while keeping physical next/prev layout intact. */
bool agx_apple9_vir_build_logical_cfg(struct agx_apple9_vir_program *program);
struct agx_apple9_block *agx_apple9_instr_block(const struct agx_apple9_vir_instr *instr);
struct agx_apple9_vir_instr *
agx_apple9_block_first_instr(const struct agx_apple9_block *block);
struct agx_apple9_vir_instr *
agx_apple9_block_last_instr(const struct agx_apple9_block *block);
struct agx_apple9_vir_instr *
agx_apple9_instr_next(const struct agx_apple9_vir_instr *instr);
struct agx_apple9_vir_instr *
agx_apple9_instr_prev(const struct agx_apple9_vir_instr *instr);

static inline struct agx_apple9_vir_instr *
agx_apple9_first_instr(const struct agx_apple9_vir_program *program)
{
   for (struct agx_apple9_block *b = program->blocks; b; b = b->next) {
      struct agx_apple9_vir_instr *ins = agx_apple9_block_first_instr(b);
      if (ins)
         return ins;
   }
   return NULL;
}

static inline struct agx_apple9_vir_instr *
agx_apple9_last_instr(const struct agx_apple9_vir_program *program)
{
   for (struct agx_apple9_block *b = program->last_block; b; b = b->prev) {
      struct agx_apple9_vir_instr *ins = agx_apple9_block_last_instr(b);
      if (ins)
         return ins;
   }
   return NULL;
}

static inline struct agx_apple9_vir_instr *
agx_apple9_instr_next_global(const struct agx_apple9_vir_instr *instr)
{
   struct agx_apple9_vir_instr *next = agx_apple9_instr_next(instr);
   if (next)
      return next;
   for (struct agx_apple9_block *b = agx_apple9_instr_block(instr)->next;
        b; b = b->next) {
      next = agx_apple9_block_first_instr(b);
      if (next)
         return next;
   }
   return NULL;
}

static inline struct agx_apple9_vir_instr *
agx_apple9_instr_prev_global(const struct agx_apple9_vir_instr *instr)
{
   struct agx_apple9_vir_instr *prev = agx_apple9_instr_prev(instr);
   if (prev)
      return prev;
   for (struct agx_apple9_block *b = agx_apple9_instr_block(instr)->prev;
        b; b = b->prev) {
      prev = agx_apple9_block_last_instr(b);
      if (prev)
         return prev;
   }
   return NULL;
}

#define agx_apple9_foreach_block(program, block)                               \
   for (struct agx_apple9_block *block = (program)->blocks; block;             \
        block = block->next)

#define agx_apple9_foreach_instr_in_block(block, instr)                        \
   for (struct agx_apple9_vir_instr *instr =                                   \
           agx_apple9_block_first_instr(block);                                \
        instr; instr = agx_apple9_instr_next(instr))

#define agx_apple9_foreach_instr_in_block_safe(block, instr)                   \
   for (struct agx_apple9_vir_instr *instr =                                   \
           agx_apple9_block_first_instr(block),                                \
        *_next_##instr = instr ? agx_apple9_instr_next(instr) : NULL;          \
        instr; instr = _next_##instr,                                          \
        _next_##instr = instr ? agx_apple9_instr_next(instr) : NULL)

#define agx_apple9_foreach_instr_in_block_rev(block, instr)                    \
   for (struct agx_apple9_vir_instr *instr =                                   \
           agx_apple9_block_last_instr(block);                                 \
        instr; instr = agx_apple9_instr_prev(instr))

/* Note: expands to nested block/instruction loops; use
 * agx_apple9_first_instr() / agx_apple9_instr_next_global() if an early
 * `break` is needed. */
#define agx_apple9_foreach_instr_global(program, block, instr)                 \
   agx_apple9_foreach_block(program, block)                                    \
      agx_apple9_foreach_instr_in_block(block, instr)

static inline unsigned
agx_apple9_vir_number_instructions(const struct agx_apple9_vir_program *program)
{
   unsigned idx = 0;
   agx_apple9_foreach_instr_global(program, _b, _ins)
      _ins->index = idx++;
   return idx;
}

/* Mark every SSA value defined by a publication producer in `pub_ssa` (which
 * must be zero-initialized and hold at least `program->value_count` bits).
 * Once agx_apple9_allocate_publications() lowers publications to A9_LOC_PUB,
 * no SSA values are publications and `pub_ssa` stays empty. */
static inline void
agx_apple9_collect_pub_ssa(const struct agx_apple9_vir_program *program,
                           BITSET_WORD *pub_ssa)
{
   if (!program || !pub_ssa || !program->value_count)
      return;
   agx_apple9_foreach_instr_global(program, _b, _ins) {
      if (!agx_apple9_vir_publishes(_ins) || !a9_dst_is_ssa(_ins->dst) ||
          _ins->dst.value >= program->value_count)
         continue;
      unsigned limit =
         MIN2((unsigned)_ins->dst.comps, program->value_count - _ins->dst.value);
      for (unsigned c = 0; c < limit; ++c)
         BITSET_SET(pub_ssa, _ins->dst.value + c);
   }
}

static inline bool
agx_apple9_vir_is_identity_ior(const struct agx_apple9_vir_instr *ins)
{
   return ins->op == AGX_APPLE9_VIR_IOR &&
          !a9_dst_is_pub(ins->dst) &&
          ins->nr_srcs == 2 &&
          a9_src_is_reg(ins->srcs[0]) && a9_src_is_reg(ins->srcs[1]) &&
          ins->srcs[0].kind == ins->srcs[1].kind &&
          ins->srcs[0].value == ins->srcs[1].value;
}

static inline void
agx_apple9_track_max_phys_gpr(struct agx_apple9_vir_program *program,
                              const struct agx_apple9_vir_instr *ins)
{
   if (a9_dst_is_gpr(ins->dst)) {
      for (unsigned c = 0; c < ins->dst.comps; ++c)
         program->max_phys_gpr = MAX2(program->max_phys_gpr, ins->dst.value + c);
   }
   for (unsigned s = 0; s < ins->nr_srcs; ++s) {
      struct a9_src src = a9_src_at(ins, s);
      if (a9_src_is_gpr(src))
         program->max_phys_gpr = MAX2(program->max_phys_gpr, src.value);
   }
}

static inline bool
agx_apple9_is_block_entry_prefix(const struct agx_apple9_vir_instr *ins)
{
   return ins->op == AGX_APPLE9_VIR_ENTRY_REG ||
          (ins->op == AGX_APPLE9_VIR_EXEC_MASK_ELSE && !ins->local_control);
}

static inline struct agx_apple9_vir_instr *
agx_apple9_block_first_phi(const struct agx_apple9_block *block)
{
   for (struct agx_apple9_vir_instr *I = agx_apple9_block_first_instr(block);
        I; I = agx_apple9_instr_next(I)) {
      if (I->op == AGX_APPLE9_VIR_PHI)
         return I;
      if (!agx_apple9_is_block_entry_prefix(I))
         break;
   }
   return NULL;
}

static inline struct agx_apple9_vir_instr *
agx_apple9_phi_next(const struct agx_apple9_vir_instr *phi)
{
   for (struct agx_apple9_vir_instr *I = agx_apple9_instr_next(phi);
        I; I = agx_apple9_instr_next(I)) {
      if (I->op == AGX_APPLE9_VIR_PHI)
         return I;
      if (!agx_apple9_is_block_entry_prefix(I))
         break;
   }
   return NULL;
}

#define agx_apple9_foreach_phi(blk, phi)                                      \
   for (struct agx_apple9_vir_instr *phi = agx_apple9_block_first_phi(blk);   \
        phi; phi = agx_apple9_phi_next(phi))
struct agx_apple9_vir_instr *
agx_apple9_vir_insert_before(struct agx_apple9_vir_program *program,
                             struct agx_apple9_vir_instr *before,
                             const struct agx_apple9_vir_instr *ins);
struct agx_apple9_vir_instr *
agx_apple9_vir_insert_after(struct agx_apple9_vir_program *program,
                            struct agx_apple9_vir_instr *after,
                            const struct agx_apple9_vir_instr *ins);
struct agx_apple9_vir_instr *
agx_apple9_vir_append_to_block(struct agx_apple9_vir_program *program,
                               struct agx_apple9_block *block,
                               const struct agx_apple9_vir_instr *ins);
void agx_apple9_vir_move_before(struct agx_apple9_vir_program *program,
                              struct agx_apple9_vir_instr *instr,
                              struct agx_apple9_vir_instr *before);
void agx_apple9_vir_move_after(struct agx_apple9_vir_program *program,
                             struct agx_apple9_vir_instr *instr,
                             struct agx_apple9_vir_instr *after);
void agx_apple9_vir_move_to_block_start(struct agx_apple9_vir_program *program,
                                        struct agx_apple9_vir_instr *instr,
                                        struct agx_apple9_block *block);
void agx_apple9_vir_move_to_block_end(struct agx_apple9_vir_program *program,
                                      struct agx_apple9_vir_instr *instr,
                                      struct agx_apple9_block *block);
void agx_apple9_vir_remove(struct agx_apple9_vir_program *program,
                          struct agx_apple9_vir_instr *instruction);
void agx_apple9_vir_remove_many(struct agx_apple9_vir_program *program,
                                struct agx_apple9_vir_instr *const *instrs,
                                unsigned count);
bool agx_apple9_instr_is_pure_alu(const struct agx_apple9_vir_instr *instruction);
bool agx_apple9_supports_special_uniform(enum agx_apple9_vir_opcode op);

bool agx_apple9_supports_saturate(const struct agx_apple9_vir_instr *instruction);
/* Known literal values stored in a contiguous, immutable main-program
 * uniform window. Preserve their constant semantics until operand selection. */
struct agx_apple9_uniform_constants {
   unsigned base, count;
   uint32_t values[AGX_APPLE9_UNIFORM_COUNT];
};
bool agx_apple9_optimize_vir_with_constants(
   struct agx_apple9_vir_program *program,
   const struct agx_apple9_uniform_constants *constants);
bool agx_apple9_encode_float_immediate(uint32_t value, uint8_t *encoded);
bool agx_apple9_encode_float_immediate_wide(uint32_t value, uint8_t *encoded,
                                            bool *low);

static inline bool
agx_apple9_float_imm_wide_valid(uint32_t bits)
{
   uint8_t encoded;
   bool low;
   return agx_apple9_encode_float_immediate_wide(bits, &encoded, &low);
}


/* Integer add/multiply-add, logic, integer minmax and select source
 * descriptors hold an 8-bit zero-extended literal; float forms hold a
 * packed minifloat. */
static inline bool
agx_apple9_instr_integer_immediates(const struct agx_apple9_vir_instr *I)
{
   if (a9_dst_is_pub(I->dst) || agx_apple9_instr_is_uniform_move(I) ||
       (I->op == AGX_APPLE9_VIR_SELECT && I->half_op))
      return false;
   return agx_apple9_vir_opcode_has_prop((enum agx_apple9_vir_opcode)I->op,
                                         AGX_APPLE9_VIR_PROP_INT_IMMEDIATE);
}

/* Floating min/max operand B and the FMA addend have a fourth mantissa
 * bit beside the minifloat byte; FMA operand B does not. */
static inline bool
agx_apple9_instr_wide_float_imm_slot(const struct agx_apple9_vir_instr *I,
                                     unsigned slot)
{
   const struct agx_apple9_vir_opcode_info *info =
      agx_apple9_vir_opcode_info((enum agx_apple9_vir_opcode)I->op);
   return info && slot < 4 && !!(info->wide_float_imm_mask & (1u << slot));
}

/* Compare operand B of a select or predicate takes a literal in the byte
 * that otherwise names a uniform: a minifloat with its sign beside it for
 * floating conditions, an 8-bit integer otherwise. */
static inline bool
agx_apple9_compare_literal_slot(const struct agx_apple9_vir_instr *I,
                                unsigned slot)
{
   if (slot != 1)
      return false;
   if (I->op == AGX_APPLE9_VIR_SELECT)
      return !I->half_op;
   return I->op == AGX_APPLE9_VIR_PREDICATE_COMPARE &&
          !I->half_op &&
          I->u.pred.form != AGX_APPLE9_PREDICATE_FORM_LOOP;
}

static inline bool
agx_apple9_compare_is_float(const struct agx_apple9_vir_instr *I)
{
   const unsigned condition = I->immediate & 0xff;
   if (I->op == AGX_APPLE9_VIR_PREDICATE_COMPARE &&
       I->u.pred.form != AGX_APPLE9_PREDICATE_FORM_SHORT)
      return condition != AGX_APPLE9_PREDICATE_EXT_IEQ;
   return condition == AGX_APPLE9_SELECT_FEQ ||
          condition == AGX_APPLE9_SELECT_FGT ||
          condition == AGX_APPLE9_SELECT_FLT;
}

static inline bool
agx_apple9_compare_literal_encodable(const struct agx_apple9_vir_instr *I,
                                     uint32_t value)
{
   uint8_t encoded;
   bool low;
   return agx_apple9_compare_is_float(I)
             ? agx_apple9_encode_float_immediate_wide(value, &encoded, &low)
             : value <= UINT8_MAX;
}

static inline bool
agx_apple9_instr_immediate_encodable(const struct agx_apple9_vir_instr *I,
                                     unsigned slot, uint32_t value)
{
   uint8_t encoded;
   bool low;
   if (agx_apple9_compare_literal_slot(I, slot))
      return agx_apple9_compare_literal_encodable(I, value);
   if (I->op == AGX_APPLE9_VIR_SELECT && (slot == 2 || slot == 3)) {
      if (I->select_float_immediates)
         return agx_apple9_encode_float_immediate_wide(value, &encoded, &low);
      return value <= UINT8_MAX;
   }
   if (agx_apple9_instr_integer_immediates(I))
      return value <= UINT8_MAX;
   if (agx_apple9_instr_wide_float_imm_slot(I, slot))
      return agx_apple9_encode_float_immediate_wide(value, &encoded, &low);
   return agx_apple9_encode_float_immediate(value, &encoded);
}

uint32_t agx_apple9_vir_emit(struct agx_apple9_vir_program *program,
                             enum agx_apple9_vir_opcode op,
                             const uint32_t *src, unsigned nr_srcs,
                             uint32_t immediate);

bool agx_apple9_vir_emit_side_effect(struct agx_apple9_vir_program *program,
                                     enum agx_apple9_vir_opcode op,
                                     const uint32_t *src, unsigned nr_srcs,
                                     uint32_t immediate);

/* After RA/scheduling, before packing. The main must end in HALT. No
 * instructions are introduced. Returns true also when there are no calls. */
bool agx_apple9_layout_object_calls(struct agx_apple9_vir_program *program,
                                   const char **reason);

/* Generalized bindless PBE image write:
 * - dimension: 0 = 2D, 1 = Cube, 2 = 2D-array (layered), 3 = 3D
 * - bits: 32 (4 RGBA data words) or 16 (2 packed RG/BA data words)
 * - coords: {x, y} for 2D; {x, y, z/layer/face} for 3D / 2D-array / Cube
 * - data: 4 words for 32-bit, 2 packed words for 16-bit
 * - integer: false = float (f32/f16), true = integer (i32/u32/i16/u16) */
bool agx_apple9_vir_emit_image_store_ex(struct agx_apple9_vir_program *program,
                                      const uint32_t *coords,
                                      const uint32_t *data, uint32_t index,
                                      unsigned dimension, unsigned bits,
                                      bool integer);

enum agx_apple9_subgroup_reduce_op {
   AGX_APPLE9_SUBGROUP_REDUCE_AND = 0,
   AGX_APPLE9_SUBGROUP_REDUCE_OR = 1,
   AGX_APPLE9_SUBGROUP_REDUCE_XOR = 2,
   AGX_APPLE9_SUBGROUP_REDUCE_IADD = 3,
   AGX_APPLE9_SUBGROUP_REDUCE_IMIN = 4,
   AGX_APPLE9_SUBGROUP_REDUCE_IMAX = 5,
   AGX_APPLE9_SUBGROUP_REDUCE_UMIN = 6,
   AGX_APPLE9_SUBGROUP_REDUCE_UMAX = 7,
   AGX_APPLE9_SUBGROUP_REDUCE_FADD = 8,
   AGX_APPLE9_SUBGROUP_REDUCE_FMUL = 9,
   AGX_APPLE9_SUBGROUP_REDUCE_FMIN = 10,
   AGX_APPLE9_SUBGROUP_REDUCE_FMAX = 11,
   AGX_APPLE9_SUBGROUP_REDUCE_HADD = 12,
   AGX_APPLE9_SUBGROUP_REDUCE_HMIN = 13,
   AGX_APPLE9_SUBGROUP_REDUCE_HMAX = 14,
};

enum agx_apple9_subgroup_reduce_flags {
   AGX_APPLE9_SUBGROUP_REDUCE_QUAD = 1u << 8,
   AGX_APPLE9_SUBGROUP_REDUCE_PREFIX = 1u << 9,
   AGX_APPLE9_SUBGROUP_REDUCE_16BIT = 1u << 10,
};

enum agx_apple9_subgroup_shuffle_mode {
   AGX_APPLE9_SUBGROUP_SHUFFLE_IDX = 0,
   AGX_APPLE9_SUBGROUP_SHUFFLE_XOR = 1,
   AGX_APPLE9_SUBGROUP_SHUFFLE_UP = 2,
   AGX_APPLE9_SUBGROUP_SHUFFLE_DOWN = 3,
   AGX_APPLE9_QUAD_SHUFFLE_IDX = 4,
   AGX_APPLE9_QUAD_SHUFFLE_XOR = 5,
};

/* Apple9 (G16G) 8x8x8 SIMD-group MMA (opcode 0xCF: CF 02 FP32 dst, CF 00 FP16 dst). */
enum agx_apple9_mma_type {
   AGX_APPLE9_MMA_BF16 = 0,
   AGX_APPLE9_MMA_F16  = 1,
   AGX_APPLE9_MMA_F32  = 2,
};

#define AGX_APPLE9_MMA_HAS_C (1u << 8)

static inline uint32_t
agx_apple9_mma_flags(enum agx_apple9_mma_type ty_a,
                     enum agx_apple9_mma_type ty_b,
                     enum agx_apple9_mma_type ty_c,
                     enum agx_apple9_mma_type ty_dst,
                     bool has_c)
{
   return ((uint32_t)ty_a & 3u) |
          (((uint32_t)ty_b & 3u) << 2) |
          (((uint32_t)ty_c & 3u) << 4) |
          (((uint32_t)ty_dst & 3u) << 6) |
          (has_c ? AGX_APPLE9_MMA_HAS_C : 0u);
}

static inline enum agx_apple9_mma_type
agx_apple9_mma_src_type(uint32_t flags, unsigned op_idx)
{
   return (enum agx_apple9_mma_type)((flags >> (op_idx * 2u)) & 3u);
}

static inline enum agx_apple9_mma_type
agx_apple9_mma_dst_type(uint32_t flags)
{
   return (enum agx_apple9_mma_type)((flags >> 6u) & 3u);
}

static inline bool
agx_apple9_mma_has_c(uint32_t flags)
{
   return !!(flags & AGX_APPLE9_MMA_HAS_C);
}

static inline unsigned
agx_apple9_mma_type_gprs(enum agx_apple9_mma_type ty)
{
   return ty == AGX_APPLE9_MMA_F32 ? 2u : 1u;
}

static inline unsigned
agx_apple9_mma_src_layout(uint32_t flags,
                          unsigned offsets[3], unsigned widths[3])
{
   widths[0] = agx_apple9_mma_type_gprs(agx_apple9_mma_src_type(flags, 0));
   widths[1] = agx_apple9_mma_type_gprs(agx_apple9_mma_src_type(flags, 1));
   widths[2] = agx_apple9_mma_has_c(flags)
                  ? agx_apple9_mma_type_gprs(agx_apple9_mma_src_type(flags, 2))
                  : 0u;
   offsets[0] = 0;
   offsets[1] = widths[0];
   offsets[2] = widths[0] + widths[1];
   return widths[0] + widths[1] + widths[2];
}

static inline unsigned
agx_apple9_mma_source_width(const struct agx_apple9_vir_instr *ins,
                            unsigned source)
{
   unsigned off[3], w[3];
   agx_apple9_mma_src_layout(ins->immediate, off, w);
   for (unsigned k = 0; k < 3; ++k) {
      if (w[k] && source == off[k])
         return w[k];
   }
   return 1;
}

uint32_t agx_apple9_vir_emit_mma(struct agx_apple9_vir_program *program,
                                 const uint32_t *src_a,
                                 const uint32_t *src_b,
                                 const uint32_t *src_c,
                                 uint32_t flags);

/* Apple10 (G17G) 16x16x16 SIMD-group matrix multiply-accumulate (MMA16). */
enum agx_apple10_mma16_type {
   AGX_APPLE10_MMA16_BF16 = 0,
   AGX_APPLE10_MMA16_F16  = 1,
   AGX_APPLE10_MMA16_U8   = 2,
   AGX_APPLE10_MMA16_S8   = 3,
};

static inline unsigned
agx_apple10_mma16_type_gprs(enum agx_apple10_mma16_type ty)
{
   return ty >= AGX_APPLE10_MMA16_U8 ? 2u : 4u;
}

static inline bool
agx_apple10_mma16_types_valid(uint8_t a_type, uint8_t b_type)
{
   return a_type <= AGX_APPLE10_MMA16_S8 && b_type <= AGX_APPLE10_MMA16_S8 &&
          (a_type < AGX_APPLE10_MMA16_U8) == (b_type < AGX_APPLE10_MMA16_U8);
}

static inline unsigned
agx_apple10_mma16_a_words(const struct agx_apple9_vir_instr *ins)
{
   return agx_apple10_mma16_type_gprs(
      (enum agx_apple10_mma16_type)ins->u.mma16.a_type);
}

static inline unsigned
agx_apple10_mma16_b_words(const struct agx_apple9_vir_instr *ins)
{
   return agx_apple10_mma16_type_gprs(
      (enum agx_apple10_mma16_type)ins->u.mma16.b_type);
}

static inline unsigned
agx_apple10_mma16_source_width(const struct agx_apple9_vir_instr *ins,
                               unsigned source)
{
   const unsigned aw = agx_apple10_mma16_a_words(ins);
   const unsigned bw = agx_apple10_mma16_b_words(ins);
   if (source == 0)
      return aw;
   if (source == aw)
      return bw;
   if (ins->u.mma16.accumulate && source == aw + bw)
      return 8u;
   return 1u;
}

static inline unsigned
agx_apple10_mma16_source_align(const struct agx_apple9_vir_instr *ins,
                               unsigned source)
{
   const unsigned aw = agx_apple10_mma16_a_words(ins);
   const unsigned bw = agx_apple10_mma16_b_words(ins);
   if (source == 0)
      return aw; /* A is aligned to its width (2 or 4). */
   if (source == aw)
      return 4u; /* B is always 4-aligned. */
   if (ins->u.mma16.accumulate && source == aw + bw)
      return 8u; /* C/D is always 8-aligned. */
   return 1u;
}

uint32_t agx_apple9_vir_emit_mma16(struct agx_apple9_vir_program *program,
                                   const uint32_t *src_a,
                                   const uint32_t *src_b,
                                   const uint32_t *src_c,
                                   enum agx_apple10_mma16_type a_type,
                                   enum agx_apple10_mma16_type b_type);
bool agx_apple9_vir_emit_rt_write(struct agx_apple9_vir_program *program,
                                  const uint32_t *data, unsigned count,
                                  uint32_t x_vreg, uint32_t s_vreg,
                                  uint8_t gb, uint8_t sp, uint8_t off,
                                  uint8_t s_unif, uint8_t b4_flags,
                                  uint8_t b5_flags, uint8_t flags);
uint32_t agx_apple9_vir_emit_rt_read(struct agx_apple9_vir_program *program,
                                     unsigned count, uint32_t x_vreg,
                                     uint32_t s_vreg, uint8_t gb, uint8_t sp,
                                     uint8_t off, uint8_t s_unif,
                                     uint8_t b4_flags, uint8_t b5_flags,
                                     uint8_t flags, uint16_t ext_le);
bool agx_apple9_vir_emit_rt_vote_ae(struct agx_apple9_vir_program *program,
                                    uint32_t ift_lo, uint32_t ift_hi,
                                    uint8_t u_as_id, uint8_t b13);
bool agx_apple9_vir_emit_rt_sync(struct agx_apple9_vir_program *program,
                                 uint8_t kind);
bool agx_apple9_vir_emit_rt_pub(struct agx_apple9_vir_program *program,
                                uint32_t val, uint8_t pub_idx, uint8_t flags);
uint32_t agx_apple9_vir_emit_rt_step_read(struct agx_apple9_vir_program *program,
                                          uint32_t s_vreg);
bool agx_apple9_vir_emit_rt_vote_af(struct agx_apple9_vir_program *program);

bool agx_apple9_vir_emit_block_image_store(
   struct agx_apple9_vir_program *program, const uint32_t src[4],
   unsigned image, unsigned format, bool multisampled, bool array,
   bool sample_zero);

bool agx_apple9_vir_set_texture_sparse(struct agx_apple9_vir_program *program,
                                       struct agx_apple9_vir_instr *sample,
                                       unsigned mask);

uint32_t agx_apple9_vir_emit_collect(struct agx_apple9_vir_program *program,
                                     const uint32_t *src, unsigned components);

/* Allocate or resize a canonical VIR_PHI's predecessor operand array. Uses
 * inline src[] for <= AGX_APPLE9_MAX_VIR_SRCS preds and sideband phi_srcs[]
 * above that; initializes all entries to AGX_APPLE9_VREG_INVALID. */
bool agx_apple9_vir_phi_alloc_srcs(struct agx_apple9_vir_instr *phi,
                                   unsigned num_preds);
/* Emit a canonical variable-arity VIR_PHI directly into `block` (or
 * program->current_block when NULL) with `num_preds` source slots. */
struct agx_apple9_vir_instr *
agx_apple9_vir_emit_phi_instr(struct agx_apple9_vir_program *program,
                              struct agx_apple9_block *block,
                              unsigned num_preds);
uint32_t agx_apple9_vir_emit_phi_canonical(struct agx_apple9_vir_program *program,
                                           struct agx_apple9_block *block,
                                           unsigned num_preds);

bool agx_apple9_vir_emit_device_store(struct agx_apple9_vir_program *program,
                                      unsigned binding, uint32_t index,
                                      const uint32_t *data, unsigned components,
                                      unsigned bits);
bool agx_apple9_vir_emit_device_atomic(
   struct agx_apple9_vir_program *program, unsigned binding, uint32_t index,
   const uint32_t *data, unsigned data_components,
   enum agx_apple9_atomic_op op, bool discard_result, uint32_t *result_out);

uint32_t agx_apple9_vir_emit_entry_reg(struct agx_apple9_vir_program *program,
                                       unsigned phys_gpr);
bool agx_apple9_vir_emit_abi_return_srcs(struct agx_apple9_vir_program *program,
                                         const struct a9_src *srcs,
                                         unsigned count);

bool agx_apple9_allocate_shared(struct agx_apple9_vir_program *program,
                                 const char **reason);
bool agx_apple9_prepare_publications(struct agx_apple9_vir_program *program,
                                     const char **reason);
bool agx_apple9_allocate_publications(struct agx_apple9_vir_program *program,
                                      const char **reason);

bool
agx_apple9_validate_mesh_control(struct agx_apple9_vir_program *program,
                                const char **reason);

static inline bool
agx_apple9_vir_is_expand_pseudo(const struct agx_apple9_vir_instr *ins)
{
   switch (ins->op) {
   case AGX_APPLE9_VIR_PUBLICATION_TUPLE:
   case AGX_APPLE9_VIR_PACK_UNORM_4X8:
   case AGX_APPLE9_VIR_PACK_SNORM_4X8:
   case AGX_APPLE9_VIR_PACK_SRGB_4X8:
   case AGX_APPLE9_VIR_PACK_HALF_2X16:
   case AGX_APPLE9_VIR_PACK_BFLOAT_2X16:
      return true;
   default:
      return false;
   }
}

bool agx_apple9_expand_pseudos(struct agx_apple9_vir_program *program,
                               const char **reason);

/* One physical Apple9/Apple10 instruction, used by the compiler and packer tests. */
struct agx_apple9_packed_instruction {
   /* Maximum single hardware instruction size is 22 bytes (Apple10 wide tex). */
   uint8_t bytes[24];
   uint8_t length;
};
static_assert(sizeof(((struct agx_apple9_packed_instruction *)0)->bytes) == 24,
              "single Apple9/Apple10 hardware instruction buffer must be 24 bytes");

bool agx_apple9_pack_vir_instruction_arch(
   const struct agx_apple9_vir_instr *instruction, enum agx_arch arch,
   struct agx_apple9_packed_instruction *packed, const char **reason);

bool agx_apple9_pack_vir_instruction(
   const struct agx_apple9_vir_instr *instruction,
   struct agx_apple9_packed_instruction *packed, const char **reason);

#ifdef __cplusplus
}
#endif

#endif
