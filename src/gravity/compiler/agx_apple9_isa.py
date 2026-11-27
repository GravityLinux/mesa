#!/usr/bin/env python3
# Copyright 2026 The Asahi Linux Contributors
# SPDX-License-Identifier: MIT
"""Declarative Apple9 ISA tables and C table generator.

Generates:
  - `agx_apple9_machine_table.{h,c}`: machine encoding descriptors and per-slot
    operand legality for every `enum agx_apple9_encoding` form.
  - `agx_apple9_vir_table.{h,c}`: VIR opcode metadata (kind, family, arity,
    property bitmasks, per-slot inline/half legality), parameterized family
    tables (fixed bytes, conversions, SFU, minmax, bit-unary, subgroup,
    barriers/fences), and the unified checked texture-mode table.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys


PUBLICATION_COUNT = 256
GPR_COUNT = 96
UNIFORM_COUNT = 256
MAX_ENCODING_OPERANDS = 11

# Register files (enum agx_apple9_register_file).
F_GPR = "AGX_APPLE9_FILE_GPR"
F_UNIFORM = "AGX_APPLE9_FILE_UNIFORM"
F_IMM = "AGX_APPLE9_FILE_IMMEDIATE"
VALID_FILES = {F_GPR, F_UNIFORM, F_IMM}
VALID_FILE_COMBOS = {
    frozenset({F_GPR}),
    frozenset({F_UNIFORM}),
    frozenset({F_GPR, F_UNIFORM}),
    frozenset({F_GPR, F_IMM}),
    frozenset({F_GPR, F_UNIFORM, F_IMM}),
}

# Operand roles (enum agx_apple9_operand_role).
DST = "AGX_APPLE9_OPERAND_DEST"
SRC0 = "AGX_APPLE9_OPERAND_SRC0"
SRC1 = "AGX_APPLE9_OPERAND_SRC1"
SRC2 = "AGX_APPLE9_OPERAND_SRC2"
SRC3 = "AGX_APPLE9_OPERAND_SRC3"
SRC4 = "AGX_APPLE9_OPERAND_SRC4"
SRC5 = "AGX_APPLE9_OPERAND_SRC5"
SRC6 = "AGX_APPLE9_OPERAND_SRC6"
SRC7 = "AGX_APPLE9_OPERAND_SRC7"
SRC8 = "AGX_APPLE9_OPERAND_SRC8"
SRC9 = "AGX_APPLE9_OPERAND_SRC9"
INDEX = "AGX_APPLE9_OPERAND_INDEX"
STORE_DATA = "AGX_APPLE9_OPERAND_STORE_DATA"
ATOMIC_DATA = "AGX_APPLE9_OPERAND_ATOMIC_DATA"
SRC_ROLES = (SRC0, SRC1, SRC2, SRC3, SRC4, SRC5, SRC6, SRC7, SRC8, SRC9)
VALID_ROLES = {DST, *SRC_ROLES, INDEX, STORE_DATA, ATOMIC_DATA}

# Operand widths (enum agx_apple9_width).
W16 = "AGX_APPLE9_WIDTH_16"
W32 = "AGX_APPLE9_WIDTH_32"
W64 = "AGX_APPLE9_WIDTH_64"
W16_32 = (W16, W32)
W16_32_64 = (W16, W32, W64)
VALID_WIDTHS = {W16, W32, W64}

# Operand flags (enum agx_apple9_operand_flag).
ALLOC = "AGX_APPLE9_OPERAND_ALLOCATABLE"
CLOBBER = "AGX_APPLE9_OPERAND_CLOBBER"
PUB = "AGX_APPLE9_OPERAND_PUBLICATION"
VALID_FLAGS = {ALLOC, CLOBBER, PUB}

# Dependency layouts (enum agx_apple9_dependency_layout).
DEP_NONE = "AGX_APPLE9_DEPENDENCY_NONE"
DEP_IDX_29_31 = "AGX_APPLE9_DEPENDENCY_INDEX_29_31"
DEP_IDX_45_47 = "AGX_APPLE9_DEPENDENCY_INDEX_45_47"
DEP_IDX_61_63 = "AGX_APPLE9_DEPENDENCY_INDEX_61_63"
DEP_MASK_12_17 = "AGX_APPLE9_DEPENDENCY_MASK_12_17"
DEP_MASK_45_61 = "AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63"
DEP_MASK_61_77 = "AGX_APPLE9_DEPENDENCY_MASK_61_63_77_79"
DEP_MASK_61_93 = "AGX_APPLE9_DEPENDENCY_MASK_61_63_93_95"
VALID_DEPS = {
    DEP_NONE, DEP_IDX_29_31, DEP_IDX_45_47, DEP_IDX_61_63,
    DEP_MASK_12_17, DEP_MASK_45_61, DEP_MASK_61_77, DEP_MASK_61_93,
}

# Prior-completion exemption classes (enum agx_apple9_completion_class).
EXEMPT_MEM = "AGX_APPLE9_COMPLETION_MEMORY"
EXEMPT_PUB = "AGX_APPLE9_COMPLETION_PUBLICATION"
EXEMPT_OTHER = "AGX_APPLE9_COMPLETION_OTHER"
EXEMPT_TEX = "AGX_APPLE9_COMPLETION_TEXTURE"
EXEMPT_IMG_STORE = "AGX_APPLE9_COMPLETION_IMAGE_STORE"
VALID_EXEMPTIONS = {
    EXEMPT_MEM, EXEMPT_PUB, EXEMPT_OTHER, EXEMPT_TEX, EXEMPT_IMG_STORE,
}


def _as_tuple(val: str | tuple[str, ...]) -> tuple[str, ...]:
    if not val:
        return ()
    if isinstance(val, str):
        return (val,)
    return tuple(val)


@dataclass(frozen=True)
class Operand:
    role: str
    files: tuple[str, ...]
    widths: tuple[str, ...]
    max_index: int
    uniform_max_index: int
    alignment_halves: int
    flags: tuple[str, ...]


@dataclass(frozen=True)
class Encoding:
    name: str
    enum_name: str
    length: int
    operands: tuple[Operand, ...]
    dependency_layout: str
    dependency_retains_sources: bool
    fixed_producer_slot: int
    fixed_producer_alternates: int
    requires_prior_completion: bool
    prior_completion_exempt: tuple[str, ...]
    split_result: bool
    uniform_src_mask: int
    immediate_src_mask: int
    half_src_mask: int
    half_src_hi_mask: int
    half_src_sext_mask: int
    wide_float_imm_mask: int
    integer_immediates: bool
    compare_literal_src1: bool


def _operand(
    role: str,
    files: tuple[str, ...],
    max_idx: int,
    *,
    widths: str | tuple[str, ...] = W32,
    align: int = 2,
    flags: str | tuple[str, ...] = ALLOC,
    umax: int = 0,
) -> Operand:
    return Operand(
        role=role, files=files, widths=_as_tuple(widths),
        max_index=max_idx, uniform_max_index=umax,
        alignment_halves=align, flags=_as_tuple(flags),
    )


def gpr(role: str, max_idx: int = GPR_COUNT - 1, *, widths: str | tuple[str, ...] = W32,
        align: int = 2, flags: str | tuple[str, ...] = ALLOC) -> Operand:
    """Ordinary GPR operand."""
    return _operand(role, (F_GPR,), max_idx, widths=widths, align=align,
                    flags=flags)


def gprs(*roles: str, max_idx: int = GPR_COUNT - 1, widths: str | tuple[str, ...] = W32,
         align: int = 2, flags: str | tuple[str, ...] = ALLOC) -> tuple[Operand, ...]:
    """Multiple identical GPR operands."""
    return tuple(gpr(r, max_idx, widths=widths, align=align, flags=flags) for r in roles)


def src_gprs(count: int, *, start: int = 0, max_idx: int = GPR_COUNT - 1,
             widths: str | tuple[str, ...] = W32, align: int = 2,
             flags: str | tuple[str, ...] = ALLOC) -> tuple[Operand, ...]:
    """Consecutive GPR source operands SRC<start>..SRC<start+count-1>."""
    if start < 0 or count <= 0 or start + count > len(SRC_ROLES):
        raise ValueError(f"invalid src_gprs range: start={start}, count={count}")
    return gprs(*SRC_ROLES[start : start + count],
                max_idx=max_idx, widths=widths, align=align, flags=flags)


def reg_src(role: str, max_idx: int = GPR_COUNT - 1, *, widths: str | tuple[str, ...] = W32,
            align: int = 2, flags: str | tuple[str, ...] = ALLOC,
            umax: int = UNIFORM_COUNT - 1) -> Operand:
    """GPR | UNIFORM ALU source operand."""
    return _operand(role, (F_GPR, F_UNIFORM), max_idx, widths=widths, align=align,
                    flags=flags, umax=umax)


def imm_src(role: str, max_idx: int = GPR_COUNT - 1, *, widths: str | tuple[str, ...] = W32,
            align: int = 2, flags: str | tuple[str, ...] = ALLOC,
            umax: int = UNIFORM_COUNT - 1) -> Operand:
    """GPR | UNIFORM | IMMEDIATE ALU source operand."""
    return _operand(role, (F_GPR, F_UNIFORM, F_IMM), max_idx, widths=widths, align=align,
                    flags=flags, umax=umax)


def gpr_imm(role: str, max_idx: int = GPR_COUNT - 1, *, widths: str | tuple[str, ...] = W32,
            align: int = 2, flags: str | tuple[str, ...] = ALLOC) -> Operand:
    """GPR | IMMEDIATE operand (no uniform file)."""
    return _operand(role, (F_GPR, F_IMM), max_idx, widths=widths, align=align,
                    flags=flags)


def uniform(role: str, max_idx: int = UNIFORM_COUNT - 1, *, widths: str | tuple[str, ...] = W32,
            align: int = 2, flags: str | tuple[str, ...] = ()) -> Operand:
    """Uniform-bank operand."""
    return _operand(role, (F_UNIFORM,), max_idx, widths=widths, align=align,
                    flags=flags)


def pub(role: str, max_idx: int = PUBLICATION_COUNT - 1, *, widths: str | tuple[str, ...] = W32,
        align: int = 2, flags: str | tuple[str, ...] = (ALLOC, PUB)) -> Operand:
    """Publication/export GPR operand."""
    return _operand(role, (F_GPR,), max_idx, widths=widths, align=align,
                    flags=flags)


def pubs(*roles: str, max_idx: int = PUBLICATION_COUNT - 1,
         widths: str | tuple[str, ...] = W32, align: int = 2) -> list[Operand]:
    """Build a list of publication operands with shared defaults."""
    return [pub(role, max_idx, widths=widths, align=align) for role in roles]


def enc(
    name: str,
    length: int,
    operands: tuple[Operand, ...] | list[Operand] = (),
    *,
    enum_name: str | None = None,
    dep: str = DEP_NONE,
    retains: bool = False,
    fixed_slot: int = 0,
    fixed_alt: int = 0,
    prior: bool = False,
    exempt: str | tuple[str, ...] = (),
    split_result: bool = False,
    half_srcs: int = 0,
    half_hi: int = 0,
    half_sext: int = 0,
    wide_float_imm: int = 0,
    int_imms: bool = False,
    cmp_lit: bool = False,
) -> Encoding:
    """Construct an Apple9 encoding descriptor with sensible defaults."""
    resolved_ops = tuple(operands)
    uniform_src_mask = 0
    immediate_src_mask = 0
    for op in resolved_ops:
        if op.role in SRC_ROLES[:4]:
            slot = SRC_ROLES.index(op.role)
            if F_UNIFORM in op.files:
                uniform_src_mask |= 1 << slot
            if F_IMM in op.files:
                immediate_src_mask |= 1 << slot
    return Encoding(
        name=name,
        enum_name=enum_name or f"AGX_APPLE9_ENC_{name.upper()}",
        length=length,
        operands=resolved_ops,
        dependency_layout=dep,
        dependency_retains_sources=retains,
        fixed_producer_slot=fixed_slot,
        fixed_producer_alternates=fixed_alt,
        requires_prior_completion=prior,
        prior_completion_exempt=_as_tuple(exempt),
        split_result=split_result,
        uniform_src_mask=uniform_src_mask,
        immediate_src_mask=immediate_src_mask,
        half_src_mask=half_srcs,
        half_src_hi_mask=half_hi,
        half_src_sext_mask=half_sext,
        wide_float_imm_mask=wide_float_imm,
        integer_immediates=int_imms,
        compare_literal_src1=cmp_lit,
    )


# Shared operand-flag shorthands.
_ALLOC_CLOB = (ALLOC, CLOBBER)

# Shared operand lists reused across sibling forms.
_FLOAT2_EXT_OPS = (
    gpr(DST),
    reg_src(SRC0),
    reg_src(SRC1),
)
_FLOAT3_EXT_OPS = (
    gpr(DST),
    reg_src(SRC0),
    imm_src(SRC1),
    imm_src(SRC2),
)
_SELECT_WIDE_OPS = (
    gpr(DST),
    reg_src(SRC0),
    imm_src(SRC1),
    imm_src(SRC2),
    imm_src(SRC3),
)
_IMAGE_WRITE_OPS = (
    pub(SRC0, PUBLICATION_COUNT - 1, align=8),
    *(pub(SRC_ROLES[i], PUBLICATION_COUNT - 1) for i in range(1, 8)),
    gpr(SRC8, 94),
    gpr(SRC9),
)


# Ordered identically to `enum agx_apple9_encoding` in agx_apple9_machine.h.
ENCODINGS: tuple[Encoding, ...] = (
    # Moves and system registers.
    # Packs to 2B mov_imm2 (r0..r15, imm <= 0x7f), 4B mov4 zero (r16..r63, imm == 0),
    # or 8B mov_imm32 (r0..r95, bit 19 = dst[6]).
    enc("mov_imm32", 8, [gpr(DST)]),
    # Short SR forms split 6-bit dest across first nibble and bits 22..23.
    enc("get_sr", 4, [gpr(DST, 63)]),
    # Extended 8B SR form reaches r0..r95 and publishes to scoreboard slots 1..6.
    enc("get_sr_extended", 8, [gpr(DST)]),
    enc("get_sr_zext16", 8, [gpr(DST)]),

    # Bit unary, conversions, and format packing.
    enc("bit_unary", 8, [gpr(DST), reg_src(SRC0)], dep=DEP_MASK_12_17, retains=True),
    enc("uint_to_float", 8, [gpr(DST), reg_src(SRC0)], dep=DEP_MASK_12_17, retains=True),
    enc("sint_to_float", 8, [gpr(DST), reg_src(SRC0)], dep=DEP_MASK_12_17, retains=True),
    enc("float_to_sint", 10, [gpr(DST), reg_src(SRC0)], dep=DEP_MASK_12_17, retains=True),
    enc("float_to_uint", 10, [gpr(DST), reg_src(SRC0)], dep=DEP_MASK_12_17, retains=True),
    enc("float_to_half_zext", 10, [gpr(DST), gpr(SRC0)], dep=DEP_IDX_45_47, retains=True),
    enc("pack_half_2x16", 12, gprs(DST, SRC0, SRC1), dep=DEP_IDX_45_47, retains=True,
        split_result=True),
    enc("float_to_bfloat_zext", 12, [gpr(DST), gpr(SRC0)], dep=DEP_MASK_45_61, retains=True),
    enc("pack_bfloat_2x16", 16, gprs(DST, SRC0, SRC1), dep=DEP_MASK_45_61, retains=True,
        split_result=True),
    enc("pack_unorm_2x16", 10, gprs(DST, SRC0, SRC1), dep=DEP_MASK_12_17, retains=True,
        half_srcs=0x3, half_hi=0x3),
    # Two native instructions; sub-instruction 0 carries the folded wait.
    enc("pack_unorm_4x8", 20, [gpr(DST), *src_gprs(4)], dep=DEP_MASK_12_17, retains=True,
        split_result=True, half_srcs=0xf, half_hi=0xf),
    enc("pack_format", 14, [gpr(DST), *src_gprs(4)], dep=DEP_MASK_12_17, retains=True),
    enc("pack_format_rgb", 14, [gpr(DST), *src_gprs(3)], dep=DEP_MASK_12_17, retains=True),
    enc("half_to_float", 6, gprs(DST, SRC0), dep=DEP_IDX_45_47, retains=True),
    enc("unpack_norm", 8, [gpr(DST, 94, widths=W64, align=2), gpr(SRC0)],
        dep=DEP_MASK_12_17, retains=True),

    # Half-precision float ALU and predicates.
    enc("half2", 6, [gpr(DST), reg_src(SRC0), reg_src(SRC1)],
        dep=DEP_IDX_45_47, retains=True),
    enc("half3", 8, [gpr(DST), reg_src(SRC0), imm_src(SRC1), imm_src(SRC2)],
        dep=DEP_IDX_61_63, retains=True, wide_float_imm=0x6),
    enc("half_minmax", 6, [gpr(DST), reg_src(SRC0), imm_src(SRC1)],
        dep=DEP_IDX_45_47, retains=True, wide_float_imm=0x2),
    enc("half_sat", 8, gprs(DST, SRC0), dep=DEP_MASK_45_61, retains=True),
    enc("half_special", 10, gprs(DST, SRC0), dep=DEP_MASK_12_17, retains=True),
    enc("half_compare_select", 10, [gpr(DST), *src_gprs(4)],
        dep=DEP_IDX_61_63, retains=True),
    enc("half_predicate_short", 6, gprs(SRC0, SRC1), dep=DEP_IDX_45_47, retains=True),
    enc("half_predicate_extended", 10, gprs(SRC0, SRC1), dep=DEP_IDX_61_63, retains=True),

    # Single-precision float ALU, cube, SFU, and derivatives.
    enc("float2_immediate_compact", 6, gprs(DST, SRC0),
        dep=DEP_IDX_45_47, retains=True),
    enc("float2_immediate_extended", 8, gprs(DST, SRC0),
        dep=DEP_MASK_45_61, retains=True),
    enc("float2_compact", 6,
        [gpr(DST, widths=W16_32, align=1),
         reg_src(SRC0, widths=W16_32, align=1),
         reg_src(SRC1, widths=W16_32, align=1)],
        dep=DEP_IDX_45_47, retains=True, half_srcs=0x3, half_hi=0x3),
    enc("float2_base", 4, gprs(DST, SRC0, SRC1, max_idx=63), half_srcs=0x3),
    enc("float2_project", 8, gprs(DST, SRC0, SRC1, align=1)),
    enc("float2_modifier_extended", 8, _FLOAT2_EXT_OPS, dep=DEP_MASK_45_61, retains=True,
        half_srcs=0x3, half_hi=0x3),
    enc("float2_abs_extended", 10, _FLOAT2_EXT_OPS, dep=DEP_MASK_45_61, retains=True,
        half_srcs=0x3, half_hi=0x3),
    enc("float2_mul_abs_extended", 12, _FLOAT2_EXT_OPS, dep=DEP_MASK_45_61, retains=True,
        half_srcs=0x3, half_hi=0x3),
    enc("float3_extended", 8, _FLOAT3_EXT_OPS, dep=DEP_IDX_61_63, retains=True,
        half_srcs=0x6, half_hi=0x4, wide_float_imm=0x4),
    enc("float3_compact", 6,
        [gpr(DST, 63), gpr(SRC0, 63), imm_src(SRC1, 63), gpr(SRC2, 63)],
        wide_float_imm=0x4),
    enc("float3_saturate_extended", 10, _FLOAT3_EXT_OPS, dep=DEP_MASK_61_77, retains=True,
        half_srcs=0x6, half_hi=0x4, wide_float_imm=0x4),
    enc("float3_modifier_extended", 12, _FLOAT3_EXT_OPS, dep=DEP_MASK_61_77, retains=True,
        half_srcs=0x6, half_hi=0x4, wide_float_imm=0x4),
    enc("cube", 12, gprs(DST, SRC0, SRC1, SRC2), dep=DEP_MASK_12_17, retains=True),
    enc("float_special", 10, gprs(DST, SRC0), dep=DEP_MASK_12_17, retains=True),
    enc("derivative", 10, gprs(DST, SRC0), dep=DEP_MASK_12_17, retains=True),

    # Integer ALU, compare-select, and bitwise logic.
    enc("int_add_extended", 10,
        [gpr(DST, widths=W16_32, align=1),
         imm_src(SRC0, widths=W16_32, align=1),
         imm_src(SRC1, widths=W16_32, align=1)],
        dep=DEP_MASK_12_17, retains=True, half_srcs=0x3, half_hi=0x3, half_sext=0x3,
        int_imms=True),
    enc("int_mad_extended", 12,
        [gpr(DST), reg_src(SRC0), imm_src(SRC1), imm_src(SRC2)],
        dep=DEP_MASK_12_17, retains=True, half_srcs=0x7, half_hi=0x7, half_sext=0x1,
        int_imms=True),
    enc("int_mul_wide", 12,
        [gpr(DST, 94, widths=W64, align=2), reg_src(SRC0), imm_src(SRC1)],
        dep=DEP_MASK_12_17, retains=True, int_imms=True),
    enc("minmax_compact", 6,
        [gpr(DST, widths=W16_32, align=1),
         reg_src(SRC0, widths=W16_32, align=1),
         imm_src(SRC1, widths=W16_32, align=1)],
        dep=DEP_IDX_45_47, retains=True, wide_float_imm=0x2),
    enc("select_gpr_wide", 10, _SELECT_WIDE_OPS, dep=DEP_IDX_61_63, retains=True,
        int_imms=True, cmp_lit=True),
    enc("select_modifier_extended", 14, _SELECT_WIDE_OPS, dep=DEP_MASK_61_93,
        retains=True, int_imms=True, cmp_lit=True),
    enc("logic_extended", 10,
        [gpr(DST), reg_src(SRC0), imm_src(SRC1)],
        dep=DEP_MASK_45_61, retains=True, int_imms=True),
    enc("logic_export", 10,
        [pub(DST), *gprs(SRC0, SRC1)],
        dep=DEP_MASK_45_61, retains=True),
    enc("logic_uniform", 10, gprs(DST, SRC0), dep=DEP_MASK_45_61,
        retains=True),

    # Uniform-bank stores (independent of GPR bank).
    enc("store_uniform", 10, [uniform(DST), gpr(SRC0)], dep=DEP_MASK_12_17, retains=True),
    enc("store_uniform_add", 10, [uniform(DST), *gprs(SRC0, SRC1)], dep=DEP_MASK_12_17,
        retains=True),
    enc("store_uniform_mad", 12, [uniform(DST), *src_gprs(3)], dep=DEP_MASK_12_17,
        retains=True),
    enc("store_uniform_mul_wide", 12,
        [uniform(DST, UNIFORM_COUNT - 2, widths=W64, align=4), *gprs(SRC0, SRC1)],
        dep=DEP_MASK_12_17, retains=True),

    # Bit shifts.
    enc("shift_extended", 10, [gpr(DST), reg_src(SRC0)], dep=DEP_MASK_12_17, retains=True),
    enc("shift_arith_register", 10, [gpr(DST), reg_src(SRC0), reg_src(SRC1)],
        dep=DEP_MASK_12_17, retains=True),
    enc("shift_logical_immediate", 12, [gpr(DST), reg_src(SRC0)], dep=DEP_MASK_12_17, retains=True),
    enc("shift_logical_register", 12, [gpr(DST), reg_src(SRC0), reg_src(SRC1)],
        dep=DEP_MASK_12_17, retains=True),

    # Predicate compares and execution-mask control flow.
    enc("predicate_compare_short", 6, [reg_src(SRC0), imm_src(SRC1)],
        dep=DEP_IDX_45_47, retains=True, cmp_lit=True),
    enc("predicate_compare_extended", 10, [reg_src(SRC0), imm_src(SRC1)],
        dep=DEP_IDX_61_63, retains=True, cmp_lit=True),
    enc("predicate_compare_loop", 10, gprs(SRC0, SRC1), dep=DEP_IDX_61_63, retains=True),
    enc("exec_mask_push", 4, dep=DEP_MASK_12_17),
    enc("exec_mask_else", 4),
    enc("exec_mask_pop", 6),
    enc("loop_mask_push", 4),
    enc("loop_mask_update", 4),
    enc("loop_mask_pop", 6),
    enc("jmp_exec_any", 10),
    enc("jmp_exec_none", 10),
    enc("break_mask_unwind", 6),

    # Fragment/graphics system values and publication exports.
    enc("get_draw_id", 4, [gpr(DST)], fixed_slot=1),
    enc("get_coverage", 4, [gpr(DST)], fixed_slot=1),
    enc("float2_export", 8, [pub(DST), *gprs(SRC0, SRC1)], dep=DEP_MASK_45_61, retains=True),

    # Image writes and block image stores.
    enc("block_store_params", 12, [pub(DST, align=8), *src_gprs(3)]),
    enc("block_store_extended_params", 16, [pub(DST, align=8), *src_gprs(4)]),
    enc("image_write_params", 32, [pub(DST, align=16), *src_gprs(8)]),
    enc("image_write_params_16", 16, [pub(DST, align=8), *src_gprs(4)]),
    # Compact 2D 32-bit tuple: publishes {x, y, r, g, b, a} omitting unused cr4/cr5.
    enc("image_write_params_2d", 24, [pub(DST, align=16), *src_gprs(6)]),
    # Asynchronous PBE write: waits on slot 1 for params and produces completion on slot 1..6.
    enc("image_write", 16, _IMAGE_WRITE_OPS),
    enc("image_write_layered", 16, _IMAGE_WRITE_OPS),
    enc("block_image_store", 12, [pub(SRC0, align=8), *pubs(SRC1, SRC2)], fixed_slot=1),
    enc("block_image_store_extended", 12, [pub(SRC0, align=8), *pubs(SRC1, SRC2, SRC3)], fixed_slot=1),

    # Texture coordinate packing and sampling.
    enc("texture_coords", 16, [pub(DST, align=4), *src_gprs(3)]),
    enc("texture_coords_mov", 8, [pub(DST, align=4), *src_gprs(2)]),
    enc("texture_lod_params", 12, [pub(DST, align=8), *src_gprs(3)]),
    enc("texture_volume_params", 16, [pub(DST, align=8), *src_gprs(4)]),
    enc("texture_lod", 14, [gpr(DST), pub(SRC0, align=8), *pubs(SRC1, SRC2, SRC3)]),
    enc("texture_grad_params", 24, [pub(DST, align=8), *src_gprs(6)]),
    enc("texture_grad_array_params", 32, [pub(DST, align=8), *src_gprs(8)]),
    enc("texture_grad_volume_params", 36, [pub(DST, align=32), *src_gprs(9)]),
    enc("texture_grad_volume_min_lod_params", 40, [pub(DST, align=32), *src_gprs(10)]),
    enc("texture_grad", 14, [gpr(DST), pub(SRC0, align=8)]),
    enc("texture_sample", 14, [gpr(DST), pub(SRC0, align=2), pub(SRC1)]),

    # Interpolation, varying/depth/coverage exports, and tilebuffer ops.
    # Sample-index input is overwritten; live values require a disposable copy.
    enc("interpolation_position", 8,
        [gpr(DST), gpr(SRC0, widths=W16_32, align=1, flags=_ALLOC_CLOB)],
        dep=DEP_MASK_12_17, half_srcs=0x1, half_hi=0x1),
    enc("iter_coord", 10, [gpr(DST), gpr(SRC0, align=1)]),
    enc("iter", 10, [gpr(DST)]),
    enc("iter_flat", 6, [gpr(DST, 93)]),
    enc("vary_store", 8, [pub(SRC0)], dep=DEP_MASK_12_17),
    enc("object_grid_export", 8, [pub(SRC0)], dep=DEP_MASK_12_17),
    # Waits via DEP_MASK_12_17 for coverage publication rather than draining before tile access.
    enc("coverage", 6, [pub(SRC0)], dep=DEP_MASK_12_17, prior=True),
    enc("depth_store", 6, [pub(SRC0, PUBLICATION_COUNT - 2, align=4), pub(SRC1)], prior=True),
    enc("publication_pair", 20, [pub(DST, PUBLICATION_COUNT - 2, align=4), *gprs(SRC0, SRC1)]),
    # Tile access opens with publications, memory loads, and texture loads in flight.
    enc("tile_access", 6, prior=True, exempt=(EXEMPT_PUB, EXEMPT_MEM, EXEMPT_TEX)),
    enc("tile_load", 12, [gpr(DST)]),
    enc("tile_store", 12, [gpr(SRC0)], dep=DEP_MASK_12_17),
    enc("tile_load_mask", 12, gprs(DST, SRC0)),
    enc("tile_store_mask", 12, gprs(SRC0, SRC1), dep=DEP_MASK_12_17),
    enc("tile_fence", 6, dep=DEP_MASK_12_17, prior=True),

    # Device memory and uniform-to-GPR moves.
    enc("device_load", 14, [gpr(DST, widths=W16_32_64, align=1), gpr(INDEX)],
        dep=DEP_MASK_12_17, retains=True),
    enc("device_load_indirect", 14,
        [gpr(DST, widths=W16_32_64, align=1), gpr(INDEX),
         gpr(SRC1, 94), gpr(SRC2)],
        dep=DEP_MASK_12_17, retains=True),
    # Pointer-pair load without an index operand (pair + byte displacement).
    enc("device_load_pointer", 14,
        [gpr(DST, widths=W16_32_64, align=1), gpr(SRC1, 94), gpr(SRC2)],
        dep=DEP_MASK_12_17, retains=True),
    # Uniform-to-GPR move: 4B mov4 for r0..r63, 10B 0x0b extended for r64..r95.
    enc("uniform_move", 4, [gpr(DST)],
        dep=DEP_IDX_29_31),
    enc("device_store", 14, [gpr(INDEX), gpr(STORE_DATA, widths=W16_32_64, align=1)],
        dep=DEP_MASK_12_17, retains=True),
    enc("device_atomic", 14, gprs(INDEX, ATOMIC_DATA),
        dep=DEP_MASK_12_17, retains=True),
    enc("device_atomic_indirect", 14,
        [*gprs(INDEX, ATOMIC_DATA),
         gpr(SRC1, 94), gpr(SRC2)],
        dep=DEP_MASK_12_17, retains=True),

    # Subgroup ops and cooperative matrix (MMA).
    enc("subgroup_ballot", 10, gprs(DST, SRC0),
        dep=DEP_MASK_12_17, retains=True),
    enc("subgroup_reduce", 8, gprs(DST, SRC0), dep=DEP_MASK_12_17, retains=True),
    enc("subgroup_shuffle", 10, [gpr(DST), gpr(SRC0), gpr_imm(SRC1)],
        dep=DEP_MASK_12_17, retains=True),
    enc("subgroup_rotate", 12, [*gprs(DST, SRC0, SRC1), gpr_imm(SRC2)],
        dep=DEP_MASK_12_17, retains=True),
    enc("mma_f32", 12, [gpr(DST, 94), *src_gprs(3)], dep=DEP_MASK_12_17, retains=True),
    enc("mma_f16", 12, [gpr(DST), *src_gprs(3)], dep=DEP_MASK_12_17, retains=True),

    # Bit-extract, snorm packing, and narrow conversions.
    enc("extr", 12, [*gprs(DST, SRC0, SRC1), gpr_imm(SRC2)], dep=DEP_MASK_12_17, retains=True),
    enc("pack_snorm_2x16", 10, gprs(DST, SRC0, SRC1), dep=DEP_MASK_12_17, retains=True,
        half_srcs=0x3, half_hi=0x3),
    enc("pack_snorm_4x8", 20, [gpr(DST), *src_gprs(4)], dep=DEP_MASK_12_17, retains=True,
        split_result=True, half_srcs=0xf, half_hi=0xf),
    enc("int_to_half", 8, [gpr(DST), reg_src(SRC0)], dep=DEP_MASK_12_17, retains=True),
    enc("float_to_narrow_int", 10, [gpr(DST), reg_src(SRC0)], dep=DEP_MASK_12_17, retains=True),

    # Synchronization, threadgroup/local/private/spill memory, and waits.
    # Barriers and device fences may issue with memory loads/atomics outstanding.
    enc("workgroup_barrier", 6, prior=True, exempt=EXEMPT_MEM),
    enc("device_fence", 6, prior=True, exempt=EXEMPT_MEM),
    enc("halt", 4, prior=True),
    enc("shared_load", 14, gprs(DST, SRC0), dep=DEP_MASK_12_17, retains=True),
    enc("shared_atomic", 12, [gpr(DST), *gprs(ATOMIC_DATA, INDEX)],
        dep=DEP_MASK_12_17, retains=True),
    enc("shared_store", 14, gprs(SRC0, SRC1), dep=DEP_MASK_12_17, retains=True),
    enc("local_store", 14, [gpr(SRC0)], dep=DEP_MASK_12_17, retains=True),
    enc("local_store_indexed", 14, gprs(SRC0, SRC1), dep=DEP_MASK_12_17, retains=True),
    enc("private_load", 12, gprs(DST, SRC0), dep=DEP_MASK_12_17, retains=True),
    enc("private_store", 10, gprs(SRC0, SRC1), dep=DEP_MASK_12_17, retains=True),
    enc("device_atomic_result", 8, [gpr(SRC0)]),
    enc("spill_store", 10, [gpr(SRC0)], dep=DEP_MASK_45_61, retains=True),
    enc("spill_load", 8, [gpr(DST)], dep=DEP_MASK_45_61),
    enc("device_store_indirect", 14,
        [gpr(INDEX), gpr(STORE_DATA, widths=W16_32_64, align=1), gpr(SRC1, 94), gpr(SRC2)],
        dep=DEP_MASK_12_17, retains=True),
    enc("tile_load_coords", 12, gprs(DST, SRC0)),
    # Standalone scoreboard wait (byte 0 = 0x06, bits 10..15 = 6-slot mask).
    enc("wait", 2),

    # Uniform-capable SFU, native mesh, object calls, and ABI return.
    enc("float_special_uniform", 10, [gpr(DST), reg_src(SRC0)], dep=DEP_MASK_12_17, retains=True),
    # T8132 r6: implicit producer completing on slot 1 (or alternate slot 2); clobbers src0 halfword.
    enc("mesh_control", 6,
        [gpr(SRC0, widths=W16, flags=_ALLOC_CLOB), gpr(SRC1, widths=W16)],
        dep=DEP_MASK_12_17, fixed_slot=1, fixed_alt=0x02,
        half_srcs=0x3, half_hi=0x3),
    enc("mesh_submit_scalar", 6,
        [gpr(SRC0, 94, flags=_ALLOC_CLOB), gpr(SRC1, flags=_ALLOC_CLOB)],
        dep=DEP_MASK_12_17, prior=True),
    enc("mesh_submit_channel", 6,
        [gpr(SRC0, 94, flags=_ALLOC_CLOB), gpr(SRC1, flags=_ALLOC_CLOB)],
        dep=DEP_MASK_12_17, prior=True),
    enc("object_call", 10, prior=True),
    enc("object_return", 4, prior=True),
    enc("object_resume", 6, prior=True),
    enc("abi_return", 4, prior=True),
    enc("pack_srgb_4x8", 20, [gpr(DST), *src_gprs(4)], dep=DEP_MASK_12_17, retains=True,
        split_result=True, half_srcs=0xf, half_hi=0xf),
    enc("unpack_norm_f16", 8, [gpr(DST), gpr(SRC0)], dep=DEP_MASK_12_17, retains=True),
    enc("pack_norm_part", 10, gprs(DST, SRC0, SRC1), dep=DEP_MASK_12_17, retains=True,
        half_srcs=0x3, half_hi=0x3),
    enc("half_conv", 6, gprs(DST, SRC0), dep=DEP_IDX_45_47, retains=True),
    enc("bfloat_conv", 8, gprs(DST, SRC0), dep=DEP_MASK_45_61, retains=True),
    enc("zero_hi16", 4, [gpr(DST)]),
    enc("get_sr16", 4, [gpr(DST)]),
    enc("pub_mov", 4, [pub(DST), gpr(SRC0)]),
)


def validate_encodings(encodings: tuple[Encoding, ...]) -> None:
    if not encodings:
        raise ValueError("ENCODINGS must not be empty")

    seen_names: set[str] = set()
    seen_enums: set[str] = set()

    for e in encodings:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", e.name):
            raise ValueError(f"invalid encoding name: {e.name!r}")
        if not re.fullmatch(r"AGX_APPLE9_ENC_[A-Z0-9_]+", e.enum_name):
            raise ValueError(f"invalid enum name: {e.enum_name!r}")
        if e.name in seen_names:
            raise ValueError(f"duplicate encoding name: {e.name!r}")
        if e.enum_name in seen_enums:
            raise ValueError(f"duplicate enum name: {e.enum_name!r}")
        seen_names.add(e.name)
        seen_enums.add(e.enum_name)

        if e.length <= 0 or e.length > 255 or (e.length % 2) != 0:
            raise ValueError(f"{e.name}: invalid length {e.length}")
        if len(e.operands) > MAX_ENCODING_OPERANDS:
            raise ValueError(f"{e.name}: {len(e.operands)} operands exceeds max {MAX_ENCODING_OPERANDS}")
        if e.dependency_layout not in VALID_DEPS:
            raise ValueError(f"{e.name}: invalid dependency_layout {e.dependency_layout!r}")
        if e.dependency_retains_sources and e.dependency_layout == DEP_NONE:
            raise ValueError(f"{e.name}: dependency_retains_sources requires dependency_layout")
        if not (0 <= e.fixed_producer_slot <= 6):
            raise ValueError(f"{e.name}: invalid fixed_producer_slot {e.fixed_producer_slot}")
        if e.fixed_producer_alternates:
            if e.fixed_producer_slot == 0:
                raise ValueError(f"{e.name}: fixed_producer_alternates requires fixed_producer_slot")
            if e.fixed_producer_alternates < 0 or e.fixed_producer_alternates > 0x3F:
                raise ValueError(f"{e.name}: invalid fixed_producer_alternates {e.fixed_producer_alternates:#x}")
        if e.prior_completion_exempt:
            if not e.requires_prior_completion:
                raise ValueError(f"{e.name}: prior_completion_exempt requires requires_prior_completion")
            for ex in e.prior_completion_exempt:
                if ex not in VALID_EXEMPTIONS:
                    raise ValueError(f"{e.name}: invalid exemption {ex!r}")
        for field_name, mask in (
            ("uniform_src_mask", e.uniform_src_mask),
            ("immediate_src_mask", e.immediate_src_mask),
            ("half_src_mask", e.half_src_mask),
            ("half_src_hi_mask", e.half_src_hi_mask),
            ("half_src_sext_mask", e.half_src_sext_mask),
            ("wide_float_imm_mask", e.wide_float_imm_mask),
        ):
            if mask & ~0xF:
                raise ValueError(f"{e.name}: {field_name} {mask:#x} exceeds 4-slot range")
        if e.half_src_hi_mask & ~e.half_src_mask:
            raise ValueError(f"{e.name}: half_src_hi_mask must be a subset of half_src_mask")
        if e.half_src_sext_mask & ~e.half_src_mask:
            raise ValueError(f"{e.name}: half_src_sext_mask must be a subset of half_src_mask")
        if e.compare_literal_src1 and not (e.immediate_src_mask & 0x2):
            raise ValueError(f"{e.name}: compare_literal_src1 requires SRC1 immediate support")

        seen_roles: set[str] = set()
        for idx, op in enumerate(e.operands):
            if op.role not in VALID_ROLES:
                raise ValueError(f"{e.name}[{idx}]: invalid role {op.role!r}")
            if op.role in seen_roles:
                raise ValueError(f"{e.name}[{idx}]: duplicate operand role {op.role!r}")
            seen_roles.add(op.role)

            if not op.files or len(op.files) != len(set(op.files)) or any(f not in VALID_FILES for f in op.files):
                raise ValueError(f"{e.name}[{idx}]: invalid files {op.files!r}")
            file_set = frozenset(op.files)
            if file_set not in VALID_FILE_COMBOS:
                raise ValueError(f"{e.name}[{idx}]: unsupported file combination {op.files!r}")
            if not op.widths or len(op.widths) != len(set(op.widths)) or any(w not in VALID_WIDTHS for w in op.widths):
                raise ValueError(f"{e.name}[{idx}]: invalid widths {op.widths!r}")
            if len(op.flags) != len(set(op.flags)) or any(fl not in VALID_FLAGS for fl in op.flags):
                raise ValueError(f"{e.name}[{idx}]: invalid flags {op.flags!r}")
            if op.alignment_halves not in (1, 2, 4, 8, 16, 32):
                raise ValueError(f"{e.name}[{idx}]: invalid alignment_halves {op.alignment_halves}")
            if not (0 <= op.max_index <= 0xFF):
                raise ValueError(f"{e.name}[{idx}]: invalid max_index {op.max_index}")
            if not (0 <= op.uniform_max_index <= UNIFORM_COUNT - 1):
                raise ValueError(f"{e.name}[{idx}]: invalid uniform_max_index {op.uniform_max_index}")

            if file_set == frozenset({F_UNIFORM}):
                if op.max_index >= UNIFORM_COUNT:
                    raise ValueError(f"{e.name}[{idx}]: uniform max_index {op.max_index} >= {UNIFORM_COUNT}")
                if PUB in op.flags:
                    raise ValueError(f"{e.name}[{idx}]: uniform operand has invalid flags {op.flags!r}")
                if op.uniform_max_index != 0:
                    raise ValueError(f"{e.name}[{idx}]: uniform-only operand should not set uniform_max_index")
            else:
                if PUB in op.flags and file_set != frozenset({F_GPR}):
                    raise ValueError(f"{e.name}[{idx}]: publication operand must use GPR file only")
                limit = PUBLICATION_COUNT if PUB in op.flags else GPR_COUNT
                if op.max_index >= limit:
                    raise ValueError(f"{e.name}[{idx}]: GPR max_index {op.max_index} >= {limit}")
                if F_UNIFORM not in file_set and op.uniform_max_index != 0:
                    raise ValueError(f"{e.name}[{idx}]: non-uniform operand must not set uniform_max_index")


def _or_expr(items: tuple[str, ...], zero: str = "0") -> str:
    return " | ".join(items) if items else zero


def render_header(encodings: tuple[Encoding, ...]) -> str:
    return (
        "/*\n"
        " * Copyright 2026 The Asahi Linux Contributors\n"
        " * SPDX-License-Identifier: MIT\n"
        " *\n"
        " * Generated by agx_apple9_isa.py -- DO NOT EDIT.\n"
        " */\n"
        "\n"
        "#ifndef AGX_APPLE9_MACHINE_TABLE_H\n"
        "#define AGX_APPLE9_MACHINE_TABLE_H\n"
        "\n"
        "#include \"agx_apple9_machine.h\"\n"
        "\n"
        f"#define AGX_APPLE9_ISA_TABLE_COUNT {len(encodings)}u\n"
        "\n"
        "extern const struct agx_apple9_encoding_info\n"
        "   agx_apple9_encodings[AGX_APPLE9_ENC_COUNT];\n"
        "\n"
        "#endif\n"
    )


def _render_operand(op: Operand) -> str:
    fields = [
        f".role = {op.role}",
        f".files = {_or_expr(op.files, 'AGX_APPLE9_FILE_NONE')}",
        f".widths = {_or_expr(op.widths)}",
        f".max_index = {op.max_index}",
    ]
    if op.uniform_max_index:
        fields.append(f".uniform_max_index = {op.uniform_max_index}")
    fields.append(f".alignment_halves = {op.alignment_halves}")
    if op.flags:
        fields.append(f".flags = {_or_expr(op.flags)}")
    return "{ " + ", ".join(fields) + " }"


def render_source(encodings: tuple[Encoding, ...]) -> str:
    lines = [
        "/*",
        " * Copyright 2026 The Asahi Linux Contributors",
        " * SPDX-License-Identifier: MIT",
        " *",
        " * Generated by agx_apple9_isa.py -- DO NOT EDIT.",
        " */",
        "",
        '#include "agx_apple9_machine_table.h"',
        "",
        "#include <assert.h>",
        "",
        "static_assert(AGX_APPLE9_ISA_TABLE_COUNT == AGX_APPLE9_ENC_COUNT,",
        '              "agx_apple9_isa.py and enum agx_apple9_encoding count mismatch");',
        f"static_assert(AGX_APPLE9_GPR_COUNT == {GPR_COUNT},",
        '              "agx_apple9_isa.py GPR_COUNT mismatch");',
        f"static_assert(AGX_APPLE9_UNIFORM_COUNT == {UNIFORM_COUNT},",
        '              "agx_apple9_isa.py UNIFORM_COUNT mismatch");',
        f"static_assert(AGX_APPLE9_PUBLICATION_COUNT == {PUBLICATION_COUNT},",
        '              "agx_apple9_isa.py PUBLICATION_COUNT mismatch");',
        f"static_assert(AGX_APPLE9_MAX_ENCODING_OPERANDS == {MAX_ENCODING_OPERANDS},",
        '              "agx_apple9_isa.py MAX_ENCODING_OPERANDS mismatch");',
        "",
        *[
            f'static_assert({e.enum_name} == {idx}u, "{e.enum_name} enum index mismatch");'
            for idx, e in enumerate(encodings)
        ],
        "",
        "const struct agx_apple9_encoding_info agx_apple9_encodings[AGX_APPLE9_ENC_COUNT] = {",
    ]

    for e in encodings:
        lines.append(f"   [{e.enum_name}] = {{")
        lines.append(f'      .name = "{e.name}",')
        lines.append(f"      .length = {e.length},")
        if e.operands:
            lines.append(f"      .operand_count = {len(e.operands)},")
        if e.dependency_layout != DEP_NONE:
            lines.append(f"      .dependency_layout = {e.dependency_layout},")
        if e.dependency_retains_sources:
            lines.append("      .dependency_retains_sources = true,")
        if e.fixed_producer_slot:
            lines.append(f"      .fixed_producer_slot = {e.fixed_producer_slot},")
        if e.fixed_producer_alternates:
            lines.append(f"      .fixed_producer_alternates = {e.fixed_producer_alternates:#x},")
        if e.requires_prior_completion:
            lines.append("      .requires_prior_completion = true,")
        if e.prior_completion_exempt:
            lines.append(f"      .prior_completion_exempt = {_or_expr(e.prior_completion_exempt)},")
        if e.split_result:
            lines.append("      .split_result = true,")
        if e.uniform_src_mask:
            lines.append(f"      .uniform_src_mask = {e.uniform_src_mask:#x},")
        if e.immediate_src_mask:
            lines.append(f"      .immediate_src_mask = {e.immediate_src_mask:#x},")
        if e.half_src_mask:
            lines.append(f"      .half_src_mask = {e.half_src_mask:#x},")
        if e.half_src_hi_mask:
            lines.append(f"      .half_src_hi_mask = {e.half_src_hi_mask:#x},")
        if e.half_src_sext_mask:
            lines.append(f"      .half_src_sext_mask = {e.half_src_sext_mask:#x},")
        if e.wide_float_imm_mask:
            lines.append(f"      .wide_float_imm_mask = {e.wide_float_imm_mask:#x},")
        if e.integer_immediates:
            lines.append("      .integer_immediates = true,")
        if e.compare_literal_src1:
            lines.append("      .compare_literal_src1 = true,")
        if e.operands:
            lines.append("      .operands = {")
            for op in e.operands:
                lines.append(f"         {_render_operand(op)},")
            lines.append("      },")
        lines.append("   },")

    lines.extend([
        "};",
        "",
        "static_assert((sizeof(agx_apple9_encodings) / sizeof(agx_apple9_encodings[0])) ==",
        "                 AGX_APPLE9_ENC_COUNT,",
        '              "every Apple9 encoding needs a machine-model entry");',
        "",
    ])
    return "\n".join(lines)


def check_against_header(encodings: tuple[Encoding, ...], header_path: Path) -> None:
    text = header_path.read_text(encoding="utf-8")
    m = re.search(r"enum\s+agx_apple9_encoding\s*\{(.*?)\};", text, flags=re.S)
    if not m:
        raise ValueError(f"could not find enum agx_apple9_encoding in {header_path}")
    body = re.sub(r"/\*.*?\*/", "", m.group(1), flags=re.S)
    body = re.sub(r"//[^\n]*", "", body)
    header_enums: list[str] = []
    for raw in body.split(","):
        tok = raw.strip()
        if not tok:
            continue
        has_assign = "=" in tok
        ident = tok.split("=", 1)[0].strip()
        if ident == "AGX_APPLE9_ENC_PSEUDO":
            continue
        if has_assign:
            raise ValueError(
                f"unexpected explicit enum value in {header_path}: {tok!r}"
            )
        if ident == "AGX_APPLE9_ENC_COUNT":
            continue
        header_enums.append(ident)

    table_enums = [e.enum_name for e in encodings]
    if header_enums != table_enums:
        missing = sorted(set(header_enums) - set(table_enums))
        extra = sorted(set(table_enums) - set(header_enums))
        raise ValueError(
            f"enum agx_apple9_encoding mismatch vs {header_path}: "
            f"header={len(header_enums)}, table={len(table_enums)}, "
            f"missing={missing}, extra={extra}"
        )


# ---------------------------------------------------------------------------
# Phase 2 & 3: VIR opcode table, parameterized families & texture-mode map
# ---------------------------------------------------------------------------

K_PSEUDO = "AGX_APPLE9_VIR_KIND_PSEUDO"
K_FIXED = "AGX_APPLE9_VIR_KIND_FIXED_FORM"
K_FAMILY = "AGX_APPLE9_VIR_KIND_FAMILY"
K_CUSTOM = "AGX_APPLE9_VIR_KIND_CUSTOM"
VALID_KINDS = {K_PSEUDO, K_FIXED, K_FAMILY, K_CUSTOM}

FAM_NONE = "AGX_APPLE9_VIR_FAMILY_NONE"
FAM_FIXED_BYTES = "AGX_APPLE9_VIR_FAMILY_FIXED_BYTES"
FAM_I2F = "AGX_APPLE9_VIR_FAMILY_I2F"
FAM_F2I = "AGX_APPLE9_VIR_FAMILY_F2I"
FAM_FSPECIAL = "AGX_APPLE9_VIR_FAMILY_FSPECIAL"
FAM_MINMAX = "AGX_APPLE9_VIR_FAMILY_MINMAX"
FAM_BIT_UNARY = "AGX_APPLE9_VIR_FAMILY_BIT_UNARY"
FAM_HALF_ALU = "AGX_APPLE9_VIR_FAMILY_HALF_ALU"
FAM_FLOAT2 = "AGX_APPLE9_VIR_FAMILY_FLOAT2"
FAM_FLOAT2_IMM = "AGX_APPLE9_VIR_FAMILY_FLOAT2_IMM"
FAM_IADD = "AGX_APPLE9_VIR_FAMILY_IADD"
FAM_LOGIC = "AGX_APPLE9_VIR_FAMILY_LOGIC"
FAM_SHIFT = "AGX_APPLE9_VIR_FAMILY_SHIFT"
VALID_FAMILIES = {
    FAM_NONE, FAM_FIXED_BYTES, FAM_I2F, FAM_F2I, FAM_FSPECIAL, FAM_MINMAX,
    FAM_BIT_UNARY, FAM_HALF_ALU, FAM_FLOAT2, FAM_FLOAT2_IMM, FAM_IADD,
    FAM_LOGIC, FAM_SHIFT,
}

P_PURE = "AGX_APPLE9_VIR_PROP_PURE_ALU"
P_PURE_MULTI = "AGX_APPLE9_VIR_PROP_PURE_ALU_MULTI_DEST"
P_SAT = "AGX_APPLE9_VIR_PROP_SATURATABLE"
P_SPEC_U = "AGX_APPLE9_VIR_PROP_SPECIAL_UNIFORM"
P_OPT_BAR = "AGX_APPLE9_VIR_PROP_OPT_BARRIER"
P_CTRL = "AGX_APPLE9_VIR_PROP_CONTROL_SIDE_EFFECT"
P_COMM = "AGX_APPLE9_VIR_PROP_COMMUTATIVE"
P_IADD_SAT = "AGX_APPLE9_VIR_PROP_INT_ADD_SAT"
P_OPT_U = "AGX_APPLE9_VIR_PROP_OPT_UNIFORM_INLINE"
P_DUAL_U = "AGX_APPLE9_VIR_PROP_INLINE_DUAL_UNIFORM"
P_FP16_HALF = "AGX_APPLE9_VIR_PROP_FP16_HALF_SRC"
P_INT_HALF = "AGX_APPLE9_VIR_PROP_INT_HALF_SRC"
P_NO_DEST = "AGX_APPLE9_VIR_PROP_NO_DEST"
P_HALF = "AGX_APPLE9_VIR_PROP_HALF_OP"
VALID_PROPS = {
    P_PURE, P_PURE_MULTI, P_SAT, P_SPEC_U, P_OPT_BAR, P_CTRL, P_COMM,
    P_IADD_SAT, P_OPT_U, P_DUAL_U, P_FP16_HALF, P_INT_HALF, P_NO_DEST, P_HALF,
}

ARITY_VAR = 0xFF
TEXTURE_MODE_INVALID = 0xFFFF
TEX_DIM_COUNT = 7


@dataclass(frozen=True)
class FixedBytes:
    bytes: tuple[int, ...]


@dataclass(frozen=True)
class I2FParams:
    b6_type_bits: int
    b7: int


@dataclass(frozen=True)
class F2IParams:
    wide: bool
    b7: int
    b8: int


@dataclass(frozen=True)
class FSpecialParams:
    family: int
    function: int
    precision: int
    rounding: int
    reciprocal: bool
    is_half_op: bool
    wide_factor: bool


@dataclass(frozen=True)
class MinMaxParams:
    select: int
    floating: bool


@dataclass(frozen=True)
class BitUnaryParams:
    b0: int
    b1: int
    uniform_alt_fmt: bool


@dataclass(frozen=True)
class VirOpcode:
    name: str
    enum_name: str
    kind: str
    family: str
    fixed_encoding: str | None
    arity: int
    inline_uniform_mask: int
    inline_immediate_mask: int
    half_src_mask: int
    half_src_hi_mask: int
    half_src_sext_mask: int
    props: tuple[str, ...]
    payload: FixedBytes | I2FParams | F2IParams | FSpecialParams | MinMaxParams | BitUnaryParams | None = None


def vir(
    name: str,
    kind: str,
    *,
    fam: str = FAM_NONE,
    enc_name: str | None = None,
    arity: int = ARITY_VAR,
    u_mask: int = 0,
    i_mask: int = 0,
    half: int = 0,
    half_hi: int = 0,
    half_sext: int = 0,
    props: str | tuple[str, ...] = (),
    payload: FixedBytes | I2FParams | F2IParams | FSpecialParams | MinMaxParams | BitUnaryParams | None = None,
) -> VirOpcode:
    return VirOpcode(
        name=name,
        enum_name=f"AGX_APPLE9_VIR_{name}",
        kind=kind,
        family=fam,
        fixed_encoding=f"AGX_APPLE9_ENC_{enc_name.upper()}" if enc_name else None,
        arity=arity,
        inline_uniform_mask=u_mask,
        inline_immediate_mask=i_mask,
        half_src_mask=half,
        half_src_hi_mask=half_hi,
        half_src_sext_mask=half_sext,
        props=_as_tuple(props),
        payload=payload,
    )


def _fixed_bytes(name: str, enc_name: str, data: tuple[int, ...], *,
                 props: tuple[str, ...] = (P_CTRL, P_NO_DEST)) -> VirOpcode:
    return vir(name, K_FIXED, fam=FAM_FIXED_BYTES, enc_name=enc_name, arity=0,
               props=props, payload=FixedBytes(data))


def _i2f(name: str, enc_name: str, is_f32_dst: bool, is_32bit_src: bool,
         is_signed: bool, *, opt_u: bool = False) -> VirOpcode:
    props = (P_PURE, P_OPT_U) if opt_u else (P_PURE,)
    b6_type = (0x08 if is_32bit_src else 0x00) | (0x04 if is_f32_dst else 0x00)
    return vir(name, K_FAMILY, fam=FAM_I2F, enc_name=enc_name, arity=1,
               u_mask=0x1, props=props,
               payload=I2FParams(b6_type, 0x60 if is_signed else 0x20))


def _f2i(name: str, enc_name: str, wide: bool, b7: int, b8: int, *,
         opt_u: bool = False) -> VirOpcode:
    props = (P_PURE, P_OPT_U) if opt_u else (P_PURE,)
    return vir(name, K_FAMILY, fam=FAM_F2I, enc_name=enc_name, arity=1,
               u_mask=0x1, props=props, payload=F2IParams(wide, b7, b8))


def _fspec(name: str, *, half: bool, family: int = 0, function: int = 0,
           precision: int = 0x40, rounding: int = 0, reciprocal: bool = False,
           wide_factor: bool = False, sat: bool = False,
           spec_u: bool = False) -> VirOpcode:
    props_list = [P_PURE]
    if half:
        props_list.append(P_HALF)
    if sat:
        props_list.append(P_SAT)
    if spec_u:
        props_list.extend((P_SPEC_U, P_OPT_U))
    enc_name = "half_special" if half else (None if spec_u else "float_special")
    return vir(name, K_FAMILY, fam=FAM_FSPECIAL, enc_name=enc_name, arity=1,
               u_mask=0x1 if spec_u else 0, props=tuple(props_list),
               payload=FSpecialParams(family, function, precision, rounding,
                                      reciprocal, half, wide_factor))


def _minmax(name: str, select: int, *, half: bool = False,
            floating: bool = False) -> VirOpcode:
    props_list = [P_PURE, P_OPT_U]
    if half:
        props_list.append(P_HALF)
    if not floating:
        props_list.append(P_COMM)
    return vir(name, K_FAMILY, fam=FAM_MINMAX,
               enc_name="half_minmax" if half else "minmax_compact", arity=2,
               u_mask=0x3, i_mask=0x2,
               props=tuple(props_list),
               payload=MinMaxParams(select, floating))


# Ordered identically to `enum agx_apple9_vir_opcode` in agx_apple9_ir.h.
VIR_OPCODES: tuple[VirOpcode, ...] = (
    vir("IMM", K_CUSTOM, arity=0, props=P_PURE),
    vir("GET_SR", K_CUSTOM, arity=0),
    vir("DEVICE_LOAD", K_CUSTOM),
    vir("PUBLICATION_TUPLE", K_CUSTOM),
    vir("TEXTURE_SAMPLE", K_CUSTOM),
    vir("IMAGE_STORE", K_CUSTOM, props=P_NO_DEST),
    vir("BLOCK_IMAGE_STORE", K_CUSTOM, props=P_NO_DEST),

    # Bit-unary family.
    vir("BIT_COUNT", K_FAMILY, fam=FAM_BIT_UNARY, enc_name="bit_unary", arity=1,
        u_mask=0x1, props=(P_PURE, P_OPT_U), payload=BitUnaryParams(0x27, 0x05, True)),
    vir("UFIND_MSB", K_FAMILY, fam=FAM_BIT_UNARY, enc_name="bit_unary", arity=1,
        u_mask=0x1, props=(P_PURE, P_OPT_U), payload=BitUnaryParams(0xA7, 0x05, False)),
    vir("BIT_REVERSE", K_FAMILY, fam=FAM_BIT_UNARY, enc_name="bit_unary", arity=1,
        u_mask=0x1, props=(P_PURE, P_OPT_U), payload=BitUnaryParams(0xA7, 0x04, False)),

    # Integer/float conversions.
    _i2f("U2F32", "uint_to_float", True, True, False, opt_u=True),
    _i2f("I2F32", "sint_to_float", True, True, True, opt_u=True),
    _f2i("F2I32", "float_to_sint", True, 0x48, 0x03, opt_u=True),
    _f2i("F2U32", "float_to_uint", True, 0x08, 0x02, opt_u=True),
    _i2f("U2F16", "int_to_half", False, True, False),
    _i2f("I2F16", "int_to_half", False, True, True),
    _i2f("U16_2F16", "int_to_half", False, False, False),
    _i2f("I16_2F16", "int_to_half", False, False, True),
    _f2i("F2I16", "float_to_narrow_int", False, 0xC8, 0x02),
    _f2i("F2U16", "float_to_narrow_int", False, 0x08, 0x03),
    _f2i("F2I8", "float_to_narrow_int", False, 0x48, 0x02),
    _f2i("F2U8", "float_to_narrow_int", False, 0x88, 0x02),

    # Half/bfloat/norm/format pack & unpack.
    vir("F2F16", K_CUSTOM, enc_name="float_to_half_zext", arity=1, props=P_PURE),
    vir("PACK_HALF_2X16", K_CUSTOM, enc_name="pack_half_2x16", arity=2, props=P_PURE),
    vir("F2BF", K_CUSTOM, enc_name="float_to_bfloat_zext", arity=1, props=P_PURE),
    vir("PACK_BFLOAT_2X16", K_CUSTOM, enc_name="pack_bfloat_2x16", arity=2, props=P_PURE),
    vir("PACK_UNORM_2X16", K_CUSTOM, enc_name="pack_unorm_2x16", arity=2,
        half=0x3, half_hi=0x3, props=(P_PURE, P_FP16_HALF)),
    vir("PACK_UNORM_4X8", K_CUSTOM, enc_name="pack_unorm_4x8", arity=4,
        half=0xf, half_hi=0xf, props=(P_PURE, P_FP16_HALF)),
    vir("PACK_SNORM_2X16", K_CUSTOM, enc_name="pack_snorm_2x16", arity=2,
        half=0x3, half_hi=0x3, props=(P_PURE, P_FP16_HALF)),
    vir("PACK_SNORM_4X8", K_CUSTOM, enc_name="pack_snorm_4x8", arity=4,
        half=0xf, half_hi=0xf, props=(P_PURE, P_FP16_HALF)),
    vir("PACK_SRGB_4X8", K_CUSTOM, enc_name="pack_srgb_4x8", arity=4,
        half=0xf, half_hi=0xf, props=(P_PURE, P_FP16_HALF)),
    vir("PACK_FORMAT", K_CUSTOM, props=P_PURE),
    vir("UNPACK_HALF", K_CUSTOM, enc_name="half_to_float", arity=1, props=P_PURE),
    vir("UNPACK_NORM", K_CUSTOM, arity=1, props=(P_PURE, P_PURE_MULTI)),

    # Integer ALU, logic, uniforms, shifts, extr, minmax.
    vir("IADD", K_FAMILY, fam=FAM_IADD, enc_name="int_add_extended", arity=2,
        u_mask=0x3, i_mask=0x3, half=0x3, half_hi=0x3, half_sext=0x3,
        props=(P_PURE, P_COMM, P_IADD_SAT, P_OPT_U, P_DUAL_U, P_INT_HALF)),
    vir("ISUB", K_FAMILY, fam=FAM_IADD, enc_name="int_add_extended", arity=2,
        u_mask=0x3, i_mask=0x3, half=0x3, half_hi=0x3, half_sext=0x3,
        props=(P_PURE, P_IADD_SAT, P_OPT_U, P_DUAL_U, P_INT_HALF)),
    vir("IMAD", K_CUSTOM, enc_name="int_mad_extended", arity=3,
        u_mask=0x7, i_mask=0x6, half=0x7, half_hi=0x7, half_sext=0x1,
        props=(P_PURE, P_COMM, P_OPT_U, P_DUAL_U, P_INT_HALF)),
    vir("IMUL_WIDE", K_CUSTOM, enc_name="int_mul_wide", arity=2,
        u_mask=0x3, i_mask=0x2,
        props=(P_PURE, P_PURE_MULTI, P_COMM, P_OPT_U, P_DUAL_U)),
    vir("IAND", K_FAMILY, fam=FAM_LOGIC, arity=2, u_mask=0x3, i_mask=0x2,
        props=(P_PURE, P_COMM, P_OPT_U)),
    vir("IANDN", K_FAMILY, fam=FAM_LOGIC, arity=2, u_mask=0x3, i_mask=0x2,
        props=P_PURE),
    vir("IOR", K_FAMILY, fam=FAM_LOGIC, arity=2, u_mask=0x3, i_mask=0x2,
        props=(P_PURE, P_COMM, P_OPT_U)),
    vir("IXOR", K_FAMILY, fam=FAM_LOGIC, arity=2, u_mask=0x3, i_mask=0x2,
        props=(P_PURE, P_COMM, P_OPT_U)),
    vir("IOR_UNIFORM", K_CUSTOM, props=P_PURE),
    vir("STORE_UNIFORM", K_CUSTOM, props=P_NO_DEST),
    vir("ISHR", K_FAMILY, fam=FAM_SHIFT, u_mask=0x3,
        props=(P_PURE, P_OPT_U, P_DUAL_U)),
    vir("USHR", K_FAMILY, fam=FAM_SHIFT, u_mask=0x3,
        props=(P_PURE, P_OPT_U, P_DUAL_U)),
    vir("ISHL", K_FAMILY, fam=FAM_SHIFT, u_mask=0x3,
        props=(P_PURE, P_OPT_U, P_DUAL_U)),
    vir("EXTR", K_CUSTOM, enc_name="extr", arity=3, i_mask=0x4, props=P_PURE),
    _minmax("IMIN", 7),
    _minmax("IMAX", 6),
    _minmax("UMIN", 5),
    _minmax("UMAX", 4),

    # Half-precision float ALU and SFU.
    vir("HADD", K_FAMILY, fam=FAM_HALF_ALU, enc_name="half2", arity=2,
        u_mask=0x3, props=(P_PURE, P_SAT, P_COMM, P_OPT_U, P_DUAL_U, P_HALF)),
    vir("HSUB", K_FAMILY, fam=FAM_HALF_ALU, enc_name="half2", arity=2,
        u_mask=0x3, props=(P_PURE, P_SAT, P_OPT_U, P_DUAL_U, P_HALF)),
    vir("HMUL", K_FAMILY, fam=FAM_HALF_ALU, enc_name="half2", arity=2,
        u_mask=0x3, props=(P_PURE, P_SAT, P_COMM, P_OPT_U, P_DUAL_U, P_HALF)),
    vir("HFMA", K_FAMILY, fam=FAM_HALF_ALU, enc_name="half3", arity=3,
        u_mask=0x7, i_mask=0x6, props=(P_PURE, P_SAT, P_COMM, P_OPT_U, P_DUAL_U, P_HALF)),
    _minmax("HMIN", 1, half=True, floating=True),
    _minmax("HMAX", 0, half=True, floating=True),
    _fspec("HRCP", half=True, family=1, precision=0x48, rounding=0x20, reciprocal=True, sat=True),
    _fspec("HRCP_F32", half=True, family=1, precision=0x48, rounding=0x20,
           reciprocal=True, wide_factor=True),
    _fspec("HRSQ", half=True, family=1, function=1, sat=True),
    _fspec("HSQRT_FACTOR", half=True, function=1, wide_factor=True),
    vir("HMUL_MIXED", K_FAMILY, fam=FAM_HALF_ALU, enc_name="half2", arity=2,
        props=(P_PURE, P_SAT, P_HALF)),
    _fspec("HEXP2", half=True, family=1, function=2, sat=True),
    _fspec("HLOG2", half=True, function=2, sat=True),
    _fspec("HFLOOR", half=True, rounding=2),
    _fspec("HCEIL", half=True, rounding=4),
    _fspec("HTRUNC", half=True, rounding=6),
    _fspec("HROUND_EVEN", half=True),

    # Single-precision float ALU, cube, SFU, derivatives, select.
    vir("FADD", K_FAMILY, fam=FAM_FLOAT2, arity=2, u_mask=0x3,
        half=0x3, half_hi=0x3,
        props=(P_PURE, P_SAT, P_COMM, P_OPT_U, P_DUAL_U, P_FP16_HALF)),
    vir("FSUB", K_FAMILY, fam=FAM_FLOAT2, arity=2, u_mask=0x3,
        half=0x3, half_hi=0x3,
        props=(P_PURE, P_SAT, P_OPT_U, P_DUAL_U, P_FP16_HALF)),
    vir("FMUL", K_FAMILY, fam=FAM_FLOAT2, arity=2, u_mask=0x3,
        half=0x3, half_hi=0x3,
        props=(P_PURE, P_SAT, P_COMM, P_OPT_U, P_DUAL_U, P_FP16_HALF)),
    vir("FMUL_PROJECT", K_FAMILY, fam=FAM_FLOAT2, enc_name="float2_project", arity=2),
    vir("FADD_IMM", K_FAMILY, fam=FAM_FLOAT2_IMM, arity=1, props=(P_PURE, P_SAT)),
    vir("FMUL_IMM", K_FAMILY, fam=FAM_FLOAT2_IMM, arity=1, props=(P_PURE, P_SAT)),
    vir("FSAT", K_CUSTOM, arity=1, props=(P_PURE, P_SAT)),
    _minmax("FMIN", 1, floating=True),
    _minmax("FMAX", 0, floating=True),
    vir("FMA", K_CUSTOM, arity=3, u_mask=0x7, i_mask=0x6, half=0x6, half_hi=0x4,
        props=(P_PURE, P_SAT, P_COMM, P_OPT_U, P_DUAL_U, P_FP16_HALF)),
    vir("CUBE", K_CUSTOM, enc_name="cube", arity=3),
    _fspec("FRCP", half=False, family=1, precision=0x48, rounding=0x20,
           reciprocal=True, sat=True),
    _fspec("FRSQ", half=False, family=1, function=1, sat=True, spec_u=True),
    _fspec("FSQRT_FACTOR", half=False, function=1, sat=True, spec_u=True),
    _fspec("FSIN_FACTOR", half=False, function=3, sat=True, spec_u=True),
    _fspec("FEXP2", half=False, family=1, function=2, sat=True, spec_u=True),
    _fspec("FLOG2", half=False, function=2, sat=True, spec_u=True),
    _fspec("FFLOOR", half=False, rounding=2, spec_u=True),
    _fspec("FCEIL", half=False, rounding=4, spec_u=True),
    _fspec("FTRUNC", half=False, rounding=6, spec_u=True),
    _fspec("FROUND_EVEN", half=False, spec_u=True),
    vir("DERIVATIVE", K_FIXED, enc_name="derivative", arity=1, props=P_SAT),
    vir("SELECT", K_CUSTOM, arity=4, u_mask=0xF, i_mask=0xE,
        props=(P_PURE, P_OPT_U, P_DUAL_U)),

    # Pre-physical SSA RA pseudos.
    vir("COLLECT", K_PSEUDO),
    vir("SPLIT", K_PSEUDO),
    vir("MOV", K_PSEUDO, arity=1),
    vir("SWAP", K_PSEUDO, arity=2, props=P_NO_DEST),
    vir("PHI", K_PSEUDO),

    # Predicates and execution-mask control flow.
    vir("PREDICATE_COMPARE", K_CUSTOM, arity=2, u_mask=0x3, i_mask=0x2,
        props=(P_CTRL, P_OPT_U, P_DUAL_U, P_NO_DEST)),
    vir("EXEC_MASK_PUSH", K_FIXED, enc_name="exec_mask_push", arity=0,
        props=(P_OPT_BAR, P_CTRL, P_NO_DEST)),
    _fixed_bytes("EXEC_MASK_ELSE", "exec_mask_else", (0x0F, 0x04, 0x04, 0x19),
                 props=(P_OPT_BAR, P_CTRL, P_NO_DEST)),
    _fixed_bytes("EXEC_MASK_POP", "exec_mask_pop", (0x0F, 0x06, 0x04, 0x01, 0x00, 0x00),
                 props=(P_OPT_BAR, P_CTRL, P_NO_DEST)),
    _fixed_bytes("LOOP_MASK_PUSH", "loop_mask_push", (0x0F, 0x05, 0x54, 0x1A),
                 props=(P_OPT_BAR, P_CTRL, P_NO_DEST)),
    vir("LOOP_MASK_UPDATE", K_FIXED, enc_name="loop_mask_update", arity=0,
        props=(P_OPT_BAR, P_CTRL, P_NO_DEST)),
    _fixed_bytes("LOOP_MASK_POP", "loop_mask_pop", (0x0F, 0x06, 0x04, 0x02, 0x00, 0x00),
                 props=(P_OPT_BAR, P_CTRL, P_NO_DEST)),
    vir("JMP_EXEC_ANY", K_FIXED, enc_name="jmp_exec_any", arity=0,
        props=(P_CTRL, P_NO_DEST)),
    vir("JMP_EXEC_NONE", K_FIXED, enc_name="jmp_exec_none", arity=0,
        props=(P_CTRL, P_NO_DEST)),
    vir("BREAK_MASK_UNWIND", K_FIXED, enc_name="break_mask_unwind", arity=0,
        props=(P_OPT_BAR, P_CTRL, P_NO_DEST)),

    # Fragment interpolation, exports, and tilebuffer ops.
    vir("INTERPOLATION_POSITION", K_FIXED, enc_name="interpolation_position", arity=1,
        half=0x1, half_hi=0x1),
    vir("ITER", K_CUSTOM),
    vir("ITER_FLAT", K_FIXED, enc_name="iter_flat", arity=0),
    vir("VARY_STORE", K_FIXED, enc_name="vary_store", arity=1, props=P_NO_DEST),
    vir("COVERAGE", K_FIXED, enc_name="coverage", arity=1, props=P_NO_DEST),
    vir("DEPTH_STORE", K_FIXED, enc_name="depth_store", arity=2, props=P_NO_DEST),
    vir("TILE_ACCESS", K_FIXED, enc_name="tile_access", arity=0, props=P_NO_DEST),
    vir("TILE_LOAD", K_CUSTOM),
    vir("TILE_STORE", K_CUSTOM, props=P_NO_DEST),
    vir("TILE_FENCE", K_FIXED, enc_name="tile_fence", arity=0, props=P_NO_DEST),

    # Device stores & atomics.
    vir("DEVICE_STORE", K_CUSTOM, props=P_NO_DEST),
    vir("DEVICE_ATOMIC", K_CUSTOM),
    vir("DEVICE_ATOMIC_RESULT", K_FIXED, enc_name="device_atomic_result", arity=1,
        props=P_NO_DEST),

    # Subgroup ops & MMA.
    vir("SUBGROUP_BALLOT", K_FIXED, enc_name="subgroup_ballot", arity=1),
    vir("SUBGROUP_REDUCE", K_CUSTOM, enc_name="subgroup_reduce", arity=1),
    vir("SUBGROUP_SHUFFLE", K_CUSTOM, enc_name="subgroup_shuffle", arity=2, i_mask=0x2),
    vir("SUBGROUP_ROTATE", K_CUSTOM, enc_name="subgroup_rotate", arity=3, i_mask=0x4),
    vir("MMA", K_CUSTOM),

    # Barriers, fences, halt, shared/private/spill memory, wait.
    vir("WORKGROUP_BARRIER", K_FIXED, enc_name="workgroup_barrier", arity=0,
        props=(P_CTRL, P_NO_DEST)),
    vir("DEVICE_FENCE", K_CUSTOM, arity=0, props=(P_CTRL, P_NO_DEST)),
    _fixed_bytes("HALT", "halt", (0x0E, 0x00, 0x00, 0x00),
                 props=(P_CTRL, P_NO_DEST)),
    vir("SHARED_LOAD", K_CUSTOM, enc_name="shared_load", arity=1),
    vir("SHARED_ATOMIC", K_CUSTOM, enc_name="shared_atomic"),
    vir("SHARED_STORE", K_CUSTOM, enc_name="shared_store", props=P_NO_DEST),
    vir("LOCAL_STORE", K_CUSTOM, props=P_NO_DEST),
    vir("PRIVATE_LOAD", K_CUSTOM, enc_name="private_load", arity=1),
    vir("PRIVATE_STORE", K_CUSTOM, enc_name="private_store", props=P_NO_DEST),
    vir("SPILL_STORE", K_FIXED, enc_name="spill_store", arity=1, props=P_NO_DEST),
    vir("SPILL_LOAD", K_FIXED, enc_name="spill_load", arity=0),
    vir("WAIT", K_FIXED, enc_name="wait", arity=0, props=(P_CTRL, P_NO_DEST)),

    # Native mesh, object calls, linked stage ABI.
    vir("MESH_CONTROL", K_FIXED, enc_name="mesh_control", arity=2,
        half=0x3, half_hi=0x3, props=(P_CTRL, P_NO_DEST)),
    vir("MESH_SUBMIT_SCALAR", K_FIXED, enc_name="mesh_submit_scalar",
        arity=2, props=(P_CTRL, P_NO_DEST)),
    vir("MESH_SUBMIT_CHANNEL", K_FIXED, enc_name="mesh_submit_channel",
        arity=2, props=(P_CTRL, P_NO_DEST)),
    vir("OBJECT_CALL", K_FIXED, enc_name="object_call", arity=0,
        props=(P_OPT_BAR, P_CTRL, P_NO_DEST)),
    _fixed_bytes("OBJECT_RETURN", "object_return", (0x8F, 0x12, 0x54, 0x00),
                 props=(P_OPT_BAR, P_CTRL, P_NO_DEST)),
    _fixed_bytes("OBJECT_RESUME", "object_resume", (0x0F, 0x06, 0x04, 0x02, 0x00, 0x00),
                 props=(P_OPT_BAR, P_CTRL, P_NO_DEST)),
    vir("OBJECT_GRID_EXPORT", K_FIXED, enc_name="object_grid_export", arity=1,
        props=P_NO_DEST),
    vir("ENTRY_REG", K_PSEUDO, arity=0),
    _fixed_bytes("ABI_RETURN", "abi_return", (0x8F, 0x02, 0x54, 0x00),
                 props=(P_OPT_BAR, P_CTRL, P_NO_DEST)),
    vir("PACK_NORM_PART", K_CUSTOM, enc_name="pack_norm_part", arity=2,
        half=0x3, half_hi=0x3, props=(P_PURE, P_FP16_HALF)),
    vir("HALF_CONV", K_CUSTOM, arity=1, props=P_PURE),
    vir("ZERO_HI16", K_CUSTOM, enc_name="zero_hi16", arity=0, props=P_PURE),
    vir("PUB_MOV", K_CUSTOM, enc_name="pub_mov", arity=1),
)


# Subgroup reduce operation table (indexed by enum agx_apple9_subgroup_reduce_op).
# Rows: (enum, b0, b1, widths, prefix, b6_base, b6_32, b7_base, b7_disc, b7_prefix, b7_s16)
SUBGROUP_REDUCE_OPS: tuple[
    tuple[str, int, int, tuple[str, ...], bool, int, int, int, int, int, int], ...
] = (
    ("AGX_APPLE9_SUBGROUP_REDUCE_AND",  0x3F, 0x00, W16_32, False, 0x10, 0x04, 0x01, 0x02, 0x00, 0x00),
    ("AGX_APPLE9_SUBGROUP_REDUCE_OR",   0xBF, 0x00, W16_32, False, 0x10, 0x04, 0x01, 0x02, 0x00, 0x00),
    ("AGX_APPLE9_SUBGROUP_REDUCE_XOR",  0x3F, 0x01, W16_32, False, 0x10, 0x04, 0x01, 0x02, 0x00, 0x00),
    ("AGX_APPLE9_SUBGROUP_REDUCE_IADD", 0xBF, 0x01, W16_32, True,  0x10, 0x04, 0x01, 0x02, 0x08, 0x00),
    ("AGX_APPLE9_SUBGROUP_REDUCE_IMIN", 0x3F, 0x02, W16_32, False, 0x10, 0x04, 0x01, 0x02, 0x00, 0x04),
    ("AGX_APPLE9_SUBGROUP_REDUCE_IMAX", 0xBF, 0x02, W16_32, False, 0x10, 0x04, 0x01, 0x02, 0x00, 0x04),
    ("AGX_APPLE9_SUBGROUP_REDUCE_UMIN", 0x3F, 0x03, W16_32, False, 0x10, 0x04, 0x01, 0x02, 0x00, 0x00),
    ("AGX_APPLE9_SUBGROUP_REDUCE_UMAX", 0xBF, 0x03, W16_32, False, 0x10, 0x04, 0x01, 0x02, 0x00, 0x00),
    ("AGX_APPLE9_SUBGROUP_REDUCE_FADD", 0x3F, 0x06, (W32,), True,  0x14, 0x00, 0x02, 0x10, 0x20, 0x00),
    ("AGX_APPLE9_SUBGROUP_REDUCE_FMUL", 0xBF, 0x06, (W32,), True,  0x14, 0x00, 0x02, 0x10, 0x20, 0x00),
    ("AGX_APPLE9_SUBGROUP_REDUCE_FMIN", 0xBF, 0x05, (W32,), False, 0x08, 0x00, 0x02, 0x10, 0x00, 0x00),
    ("AGX_APPLE9_SUBGROUP_REDUCE_FMAX", 0xBF, 0x07, (W32,), False, 0x08, 0x00, 0x02, 0x10, 0x00, 0x00),
    ("AGX_APPLE9_SUBGROUP_REDUCE_HADD", 0x3F, 0x04, (W16,), True,  0x88, 0x00, 0x00, 0x08, 0x10, 0x00),
    ("AGX_APPLE9_SUBGROUP_REDUCE_HMIN", 0xBF, 0x05, (W16,), False, 0x08, 0x00, 0x03, 0x10, 0x00, 0x00),
    ("AGX_APPLE9_SUBGROUP_REDUCE_HMAX", 0xBF, 0x07, (W16,), False, 0x08, 0x00, 0x03, 0x10, 0x00, 0x00),
)

# Private scratch memory format table: (fmt, shift) indexed by u8/u16/u32/u32x2/u32x3/u32x4.
PRIVATE_MEM_FORMATS: tuple[tuple[int, int], ...] = (
    (0x21, 0),  # u8
    (0x01, 1),  # u16
    (0x09, 2),  # u32
    (0x19, 3),  # u32x2
    (0x1D, 0),  # u32x3
    (0x17, 0),  # u32x4
)

# Shared/threadgroup memory format table: (width_tag, load_lo, store_lo, load_hi).
SHARED_MEM_FORMATS: tuple[tuple[int, int, int, int], ...] = (
    (0x84, 0x40, 0x10, 0x08),  # u8
    (0x04, 0x80, 0x20, 0x08),  # u16
    (0x24, 0xC0, 0x30, 0x08),  # u16x2
    (0x1C, 0x00, 0x40, 0x09),  # u16x4
    (0x44, 0xC0, 0x30, 0x08),  # u32
    (0x64, 0x00, 0x40, 0x09),  # u32x2
    (0x74, 0x00, 0x00, 0x08),  # u32x3
    (0x5C, 0x00, 0x00, 0x08),  # u32x4
)

# Subgroup shuffle mode table (indexed by enum agx_apple9_subgroup_shuffle_mode).
SUBGROUP_SHUFFLE_MODES: tuple[tuple[str, int, int], ...] = (
    ("AGX_APPLE9_SUBGROUP_SHUFFLE_IDX",  0x47, 0x04),
    ("AGX_APPLE9_SUBGROUP_SHUFFLE_XOR",  0xC7, 0x04),
    ("AGX_APPLE9_SUBGROUP_SHUFFLE_UP",   0x47, 0x05),
    ("AGX_APPLE9_SUBGROUP_SHUFFLE_DOWN", 0xC7, 0x05),
    ("AGX_APPLE9_QUAD_SHUFFLE_IDX",      0x47, 0x00),
    ("AGX_APPLE9_QUAD_SHUFFLE_XOR",      0xC7, 0x00),
)

# Workgroup barrier mode table (indexed by enum agx_apple9_workgroup_barrier_mode).
WORKGROUP_BARRIER_MODES: tuple[tuple[str, int, int], ...] = (
    ("AGX_APPLE9_WORKGROUP_BARRIER_SHARED", 0x61, 0x09),
    ("AGX_APPLE9_WORKGROUP_BARRIER_NONE",   0x41, 0x09),
    ("AGX_APPLE9_WORKGROUP_BARRIER_DEVICE", 0x85, 0x08),
)

# Hardware device fence mode table (indexed by enum agx_apple9_fence_mode 0..10).
DEVICE_FENCE_MODES: tuple[tuple[str, int, int, int, bool], ...] = (
    ("AGX_APPLE9_FENCE_DEVICE",                     0x54, 0x84, 0x0A, False),
    ("AGX_APPLE9_FENCE_RASTER_ORDER",               0x54, 0xC4, 0x08, False),
    ("AGX_APPLE9_FENCE_OBJECT_GRID",                0x54, 0x44, 0x0A, False),
    ("AGX_APPLE9_FENCE_DEVICE_ACQUIRE",             0x54, 0x84, 0x0A, False),
    ("AGX_APPLE9_FENCE_IMAGE_WRITE",                0x54, 0x50, 0x06, True),
    ("AGX_APPLE9_FENCE_TEX_INVALIDATE",             0x54, 0xD0, 0x06, False),
    ("AGX_APPLE9_FENCE_IMAGE_WRITE_FS",             0x64, 0x50, 0x06, True),
    ("AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP",      0x54, 0x51, 0x0E, True),
    ("AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP",   0x54, 0xD1, 0x0E, False),
    ("AGX_APPLE9_FENCE_IMAGE_WRITE_WORKGROUP_MEM",  0x54, 0x50, 0x0E, True),
    ("AGX_APPLE9_FENCE_TEX_INVALIDATE_WORKGROUP_MEM", 0x54, 0xD0, 0x0E, False),
)

# Unified checked texture-mode table (shared by lowering and packer).
# Kind indices match enum agx_apple9_texture_mode_kind:
#   0 = IMPLICIT, 1 = EXPLICIT_LOD, 2 = BIAS, 3 = GRAD
TEX_IMPLICIT = 0
TEX_EXPLICIT = 1
TEX_BIAS = 2
TEX_GRAD = 3
TEX_KIND_NAMES = (
    "AGX_APPLE9_TEX_MODE_IMPLICIT",
    "AGX_APPLE9_TEX_MODE_EXPLICIT_LOD",
    "AGX_APPLE9_TEX_MODE_BIAS",
    "AGX_APPLE9_TEX_MODE_GRAD",
)

# Measured (base_mode -> offset_mode) pairs (artifacts/msl-encodings-20261011
# and array-offset-probe). Shared by agx_apple9_texture_offset_mode() and the
# checked texture-mode table below.
TEXTURE_OFFSET_PAIRS: tuple[tuple[int, int], ...] = (
    (0x0000, 0x0201),  # 2D implicit LOD / gather
    (0x0004, 0x0281),  # 2D bias
    (0x0804, 0x02C1),  # 2D bias + min_lod
    (0x0100, 0x0211),  # 2D explicit LOD
    (0x0408, 0x0301),  # 2D array implicit LOD / gather
    (0x040C, 0x0381),  # 2D array bias
    (0x0508, 0x0651),  # 2D array explicit LOD
    (0x050C, 0x0309),  # 2D array gradient
    (0x051C, 0x0349),  # 2D array gradient + min_lod
    (0x0528, 0x027B),  # 2D array compare explicit LOD
    (0x052C, 0x0329),  # 2D array compare gradient
    (0x0104, 0x0209),  # 2D gradient
    (0x0114, 0x0249),  # 2D gradient + min_lod
    (0x0020, 0x0221),  # 2D compare implicit LOD
    (0x0024, 0x02A1),  # 2D compare bias
    (0x0820, 0x0261),  # 2D compare + min_lod
    (0x0824, 0x02E1),  # 2D compare bias + min_lod
    (0x0120, 0x0231),  # 2D compare explicit LOD
    (0x0124, 0x0229),  # 2D compare gradient
    (0x0134, 0x0269),  # 2D compare gradient + min_lod
    (0x0420, 0x0321),  # 2D array compare implicit LOD / gather
    (0x042C, 0x03A1),  # 2D array compare dynamic bias
    (0x0C20, 0x0361),  # 2D array compare + min_lod
    (0x0180, 0x0291),  # 3D implicit LOD (historical measured pair)
    (0x2180, 0x0391),  # 3D implicit LOD + min_lod
    (0x0190, 0x0299),  # 3D bias
    (0x2190, 0x02D9),  # 3D bias + min_lod
    (0x2188, 0x0219),  # 3D explicit LOD
    (0x019C, 0x0319),  # 3D gradient
    (0x219C, 0x0359),  # 3D gradient + min_lod
)

# Rows: (kind, dim, shadow, min_lod, base_mode, offset_mode)
# Dimensions: 0=2D, 1=Cube, 2=2D-array, 3=3D, 4=Cube-array, 5=1D, 6=1D-array.
# Note: 2DA bias+min_lod base (0x000C) and 2DA shadow bias+min_lod base/off
# (0x0042 / 0x0102) use an extended 5/6-param tuple (b11=0x08 for shadow) and
# are intentionally omitted from the 4-param volume table below. Unbiased
# 2D/2DA implicit min_lod+offset modes (0x0241 / 0x0341) are likewise omitted
# because apple9_lower_min_lod() lowers 2D/2DA implicit min_lod to zero-bias
# txb (0x02C1 / 0x03C1).
TEXTURE_MODES: tuple[tuple[int, int, bool, bool, int | None, int | None], ...] = (
    # Implicit LOD (ENC_TEXTURE_SAMPLE for 2D/1D/1D-array; ENC_TEXTURE_LOD imm=2 for array).
    (TEX_IMPLICIT, 0, False, False, 0x0000, 0x0201),
    (TEX_IMPLICIT, 0, True,  False, 0x0020, 0x0221),
    (TEX_IMPLICIT, 2, False, False, 0x0408, 0x0301),
    (TEX_IMPLICIT, 2, True,  False, 0x0420, 0x0321),
    (TEX_IMPLICIT, 4, True,  False, 0x0430, None),
    (TEX_IMPLICIT, 5, False, False, 0x0080, None),
    (TEX_IMPLICIT, 5, True,  False, 0x00A0, None),
    (TEX_IMPLICIT, 6, False, False, 0x00A0, None),
    (TEX_IMPLICIT, 6, True,  False, 0x00A0, None),

    # Explicit LOD (ENC_TEXTURE_LOD imm=0; with min_lod=True this is implicit+min_lod).
    (TEX_EXPLICIT, 0, False, False, 0x0100, 0x0211),
    (TEX_EXPLICIT, 0, True,  False, 0x0120, 0x0231),
    (TEX_EXPLICIT, 0, True,  True,  0x0820, 0x0261),
    (TEX_EXPLICIT, 1, False, False, 0x0300, None),
    (TEX_EXPLICIT, 1, False, True,  0x0810, None),
    (TEX_EXPLICIT, 1, True,  False, 0x0320, None),
    (TEX_EXPLICIT, 2, False, False, 0x0508, 0x0651),
    (TEX_EXPLICIT, 2, True,  False, 0x0528, 0x027B),
    (TEX_EXPLICIT, 2, True,  True,  0x0C20, 0x0361),
    (TEX_EXPLICIT, 3, False, False, 0x2188, 0x0219),
    (TEX_EXPLICIT, 3, False, True,  0x2180, 0x0391),
    (TEX_EXPLICIT, 3, True,  False, 0x21A8, None),
    (TEX_EXPLICIT, 4, False, False, 0x0308, None),
    (TEX_EXPLICIT, 4, False, True,  0x0C10, None),
    (TEX_EXPLICIT, 4, True,  False, 0x0328, None),
    (TEX_EXPLICIT, 5, False, False, 0x0080, None),
    (TEX_EXPLICIT, 5, True,  False, 0x00A0, None),
    (TEX_EXPLICIT, 6, False, False, 0x00A0, None),
    (TEX_EXPLICIT, 6, True,  False, 0x00A0, None),

    # Biased LOD (ENC_TEXTURE_LOD imm=1).
    (TEX_BIAS, 0, False, False, 0x0004, 0x0281),
    (TEX_BIAS, 0, False, True,  0x0804, 0x02C1),
    (TEX_BIAS, 0, True,  False, 0x0024, 0x02A1),
    (TEX_BIAS, 0, True,  True,  0x0824, 0x02E1),
    (TEX_BIAS, 1, False, False, 0x0014, None),
    (TEX_BIAS, 1, False, True,  0x0814, None),
    (TEX_BIAS, 1, True,  False, 0x0034, None),
    (TEX_BIAS, 2, False, False, 0x040C, 0x0381),
    (TEX_BIAS, 2, False, True,  None,   0x03C1),  # offset-only measured form
    (TEX_BIAS, 2, True,  False, 0x042C, 0x03A1),
    (TEX_BIAS, 3, False, False, 0x0190, 0x0299),
    (TEX_BIAS, 3, False, True,  0x2190, 0x02D9),
    (TEX_BIAS, 3, True,  False, 0x01B0, None),
    (TEX_BIAS, 4, False, False, 0x001C, None),
    (TEX_BIAS, 4, True,  False, 0x0038, None),
    (TEX_BIAS, 5, False, False, 0x0080, None),
    (TEX_BIAS, 5, True,  False, 0x00A0, None),
    (TEX_BIAS, 6, False, False, 0x00A0, None),
    (TEX_BIAS, 6, True,  False, 0x00A0, None),

    # Explicit gradients (ENC_TEXTURE_GRAD imm=0).
    (TEX_GRAD, 0, False, False, 0x0104, 0x0209),
    (TEX_GRAD, 0, False, True,  0x0114, 0x0249),
    (TEX_GRAD, 0, True,  False, 0x0124, 0x0229),
    (TEX_GRAD, 0, True,  True,  0x0134, 0x0269),
    (TEX_GRAD, 1, False, False, 0x0304, None),
    (TEX_GRAD, 1, True,  False, 0x0324, None),
    (TEX_GRAD, 2, False, False, 0x050C, 0x0309),
    (TEX_GRAD, 2, False, True,  0x051C, 0x0349),
    (TEX_GRAD, 2, True,  False, 0x052C, 0x0329),
    (TEX_GRAD, 2, True,  True,  None,   0x0369),  # offset-only measured form
    (TEX_GRAD, 3, False, False, 0x019C, 0x0319),
    (TEX_GRAD, 3, False, True,  0x219C, 0x0359),
    (TEX_GRAD, 3, True,  False, 0x01BC, None),
    (TEX_GRAD, 4, False, False, 0x030C, None),
    (TEX_GRAD, 4, True,  False, 0x032C, None),
    (TEX_GRAD, 5, False, False, 0x0104, 0x0209),
    (TEX_GRAD, 5, True,  False, 0x0124, 0x0229),
    (TEX_GRAD, 6, False, False, 0x0104, 0x0209),
    (TEX_GRAD, 6, True,  False, 0x0124, 0x0229),
)

TEXTURE_FETCH_MODES: dict[int, int] = {
    0: 0x2480,
    2: 0x24A0,
    3: 0x0198,
    5: 0x0C80,
    6: 0x0CA0,
}

TEXTURE_MS_MODES: dict[int, int] = {
    0: 0x1480,
    2: 0x14A0,
}


def _build_family_tables(
    opcodes: tuple[VirOpcode, ...],
) -> tuple[
    dict[str, int],
    list[tuple[str, FixedBytes]],
    list[tuple[str, I2FParams]],
    list[tuple[str, F2IParams]],
    list[tuple[str, FSpecialParams]],
    list[tuple[str, MinMaxParams]],
    list[tuple[str, BitUnaryParams]],
]:
    family_indices: dict[str, int] = {}
    fixed_bytes: list[tuple[str, FixedBytes]] = []
    i2f: list[tuple[str, I2FParams]] = []
    f2i: list[tuple[str, F2IParams]] = []
    fspec: list[tuple[str, FSpecialParams]] = []
    minmax: list[tuple[str, MinMaxParams]] = []
    bit_unary: list[tuple[str, BitUnaryParams]] = []

    for op in opcodes:
        if op.payload is None:
            family_indices[op.enum_name] = 0
        elif isinstance(op.payload, FixedBytes):
            family_indices[op.enum_name] = len(fixed_bytes)
            fixed_bytes.append((op.enum_name, op.payload))
        elif isinstance(op.payload, I2FParams):
            family_indices[op.enum_name] = len(i2f)
            i2f.append((op.enum_name, op.payload))
        elif isinstance(op.payload, F2IParams):
            family_indices[op.enum_name] = len(f2i)
            f2i.append((op.enum_name, op.payload))
        elif isinstance(op.payload, FSpecialParams):
            family_indices[op.enum_name] = len(fspec)
            fspec.append((op.enum_name, op.payload))
        elif isinstance(op.payload, MinMaxParams):
            family_indices[op.enum_name] = len(minmax)
            minmax.append((op.enum_name, op.payload))
        elif isinstance(op.payload, BitUnaryParams):
            family_indices[op.enum_name] = len(bit_unary)
            bit_unary.append((op.enum_name, op.payload))
        else:
            raise ValueError(f"{op.name}: unsupported payload type")

    return family_indices, fixed_bytes, i2f, f2i, fspec, minmax, bit_unary


def validate_vir_tables(
    encodings: tuple[Encoding, ...],
    opcodes: tuple[VirOpcode, ...],
) -> None:
    enc_by_enum = {e.enum_name: e for e in encodings}
    seen_names: set[str] = set()

    payload_for_family = {
        FAM_FIXED_BYTES: FixedBytes,
        FAM_I2F: I2FParams,
        FAM_F2I: F2IParams,
        FAM_FSPECIAL: FSpecialParams,
        FAM_MINMAX: MinMaxParams,
        FAM_BIT_UNARY: BitUnaryParams,
    }

    for op in opcodes:
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", op.name):
            raise ValueError(f"invalid VIR opcode name: {op.name!r}")
        if op.name in seen_names:
            raise ValueError(f"duplicate VIR opcode: {op.name!r}")
        seen_names.add(op.name)

        if op.kind not in VALID_KINDS:
            raise ValueError(f"{op.name}: invalid kind {op.kind!r}")
        if op.family not in VALID_FAMILIES:
            raise ValueError(f"{op.name}: invalid family {op.family!r}")
        if len(op.props) != len(set(op.props)) or any(p not in VALID_PROPS for p in op.props):
            raise ValueError(f"{op.name}: invalid props {op.props!r}")
        if op.arity != ARITY_VAR and not (0 <= op.arity <= 10):
            raise ValueError(f"{op.name}: invalid arity {op.arity}")

        for fname, mask in (
            ("inline_uniform_mask", op.inline_uniform_mask),
            ("inline_immediate_mask", op.inline_immediate_mask),
            ("half_src_mask", op.half_src_mask),
            ("half_src_hi_mask", op.half_src_hi_mask),
            ("half_src_sext_mask", op.half_src_sext_mask),
        ):
            if mask & ~0xF:
                raise ValueError(f"{op.name}: {fname} {mask:#x} exceeds 4-slot range")
        if op.half_src_hi_mask & ~op.half_src_mask:
            raise ValueError(f"{op.name}: half_src_hi_mask must be a subset of half_src_mask")
        if op.half_src_sext_mask & ~op.half_src_mask:
            raise ValueError(f"{op.name}: half_src_sext_mask must be a subset of half_src_mask")

        expected_payload = payload_for_family.get(op.family)
        if expected_payload is None:
            if op.payload is not None:
                raise ValueError(f"{op.name}: unexpected payload for family {op.family}")
        else:
            if not isinstance(op.payload, expected_payload):
                raise ValueError(f"{op.name}: family {op.family} requires {expected_payload.__name__}")

        if op.fixed_encoding is not None:
            if op.fixed_encoding not in enc_by_enum:
                raise ValueError(f"{op.name}: unknown fixed_encoding {op.fixed_encoding!r}")
            e = enc_by_enum[op.fixed_encoding]
            if isinstance(op.payload, FixedBytes):
                if len(op.payload.bytes) != e.length or len(op.payload.bytes) > 6:
                    raise ValueError(f"{op.name}: fixed bytes length {len(op.payload.bytes)} != encoding length {e.length}")
            if op.inline_uniform_mask & ~e.uniform_src_mask:
                raise ValueError(
                    f"{op.name}: inline_uniform_mask {op.inline_uniform_mask:#x} "
                    f"exceeds {e.name} uniform_src_mask {e.uniform_src_mask:#x}"
                )
            if op.inline_immediate_mask & ~e.immediate_src_mask:
                raise ValueError(
                    f"{op.name}: inline_immediate_mask {op.inline_immediate_mask:#x} "
                    f"exceeds {e.name} immediate_src_mask {e.immediate_src_mask:#x}"
                )
            if op.half_src_mask & ~e.half_src_mask:
                raise ValueError(f"{op.name}: half_src_mask exceeds {e.name} half_src_mask")
            if op.half_src_hi_mask & ~e.half_src_hi_mask:
                raise ValueError(f"{op.name}: half_src_hi_mask exceeds {e.name} half_src_hi_mask")
            if op.half_src_sext_mask & ~e.half_src_sext_mask:
                raise ValueError(f"{op.name}: half_src_sext_mask exceeds {e.name} half_src_sext_mask")

    # Validate texture mode table consistency against TEXTURE_OFFSET_PAIRS.
    offset_map = dict(TEXTURE_OFFSET_PAIRS)
    if len(offset_map) != len(TEXTURE_OFFSET_PAIRS):
        raise ValueError("duplicate base mode in TEXTURE_OFFSET_PAIRS")

    seen_tex_keys: set[tuple[int, int, bool, bool]] = set()
    for kind, dim, shadow, min_lod, base_mode, ofs_mode in TEXTURE_MODES:
        key = (kind, dim, shadow, min_lod)
        if not (0 <= kind < len(TEX_KIND_NAMES)):
            raise ValueError(f"invalid texture mode kind {kind}")
        if not (0 <= dim < TEX_DIM_COUNT):
            raise ValueError(f"invalid texture dimension {dim}")
        if key in seen_tex_keys:
            raise ValueError(f"duplicate TEXTURE_MODES key {key}")
        seen_tex_keys.add(key)
        if base_mode is None and ofs_mode is None:
            raise ValueError(f"empty TEXTURE_MODES row {key}")
        if base_mode is not None:
            if not (0 <= base_mode < TEXTURE_MODE_INVALID):
                raise ValueError(f"invalid base_mode {base_mode:#x} for {key}")
            expected_ofs = offset_map.get(base_mode)
            if ofs_mode != expected_ofs:
                raise ValueError(
                    f"TEXTURE_MODES {key}: base {base_mode:#06x} offset_mode "
                    f"{ofs_mode} disagrees with TEXTURE_OFFSET_PAIRS ({expected_ofs})"
                )
        if ofs_mode is not None and not (0 <= ofs_mode < TEXTURE_MODE_INVALID):
            raise ValueError(f"invalid offset_mode {ofs_mode:#x} for {key}")


def _extract_enum_idents(header_path: Path, enum_name: str) -> list[str]:
    text = header_path.read_text(encoding="utf-8")
    m = re.search(rf"enum\s+{enum_name}\s*\{{(.*?)\}};", text, flags=re.S)
    if not m:
        raise ValueError(f"could not find enum {enum_name} in {header_path}")
    body = re.sub(r"/\*.*?\*/", "", m.group(1), flags=re.S)
    body = re.sub(r"//[^\n]*", "", body)
    idents: list[str] = []
    for raw in body.split(","):
        tok = raw.strip()
        if not tok:
            continue
        ident = tok.split("=", 1)[0].strip()
        idents.append(ident)
    return idents


def check_against_ir_header(opcodes: tuple[VirOpcode, ...], header_path: Path) -> None:
    header_ops = _extract_enum_idents(header_path, "agx_apple9_vir_opcode")
    table_ops = [op.enum_name for op in opcodes]
    if header_ops != table_ops:
        missing = sorted(set(header_ops) - set(table_ops))
        extra = sorted(set(table_ops) - set(header_ops))
        raise ValueError(
            f"enum agx_apple9_vir_opcode mismatch vs {header_path}: "
            f"header={len(header_ops)}, table={len(table_ops)}, "
            f"missing={missing}, extra={extra}"
        )

    for enum_name, expected in (
        ("agx_apple9_subgroup_reduce_op", [r[0] for r in SUBGROUP_REDUCE_OPS]),
        ("agx_apple9_subgroup_shuffle_mode", [r[0] for r in SUBGROUP_SHUFFLE_MODES]),
        ("agx_apple9_workgroup_barrier_mode", [r[0] for r in WORKGROUP_BARRIER_MODES]),
    ):
        hdr = _extract_enum_idents(header_path, enum_name)
        if hdr != expected:
            raise ValueError(f"enum {enum_name} mismatch vs {header_path}: {hdr} != {expected}")

    hdr_fences = _extract_enum_idents(header_path, "agx_apple9_fence_mode")
    expected_fences = [r[0] for r in DEVICE_FENCE_MODES] + ["AGX_APPLE9_FENCE_COMPILER_BARRIER"]
    if hdr_fences != expected_fences:
        raise ValueError(
            f"enum agx_apple9_fence_mode mismatch vs {header_path}: {hdr_fences} != {expected_fences}"
        )


def render_vir_header(opcodes: tuple[VirOpcode, ...]) -> str:
    _, fixed_bytes, i2f, f2i, fspec, minmax, bit_unary = _build_family_tables(opcodes)
    return (
        "/*\n"
        " * Copyright 2026 The Asahi Linux Contributors\n"
        " * SPDX-License-Identifier: MIT\n"
        " *\n"
        " * Generated by agx_apple9_isa.py -- DO NOT EDIT.\n"
        " */\n"
        "\n"
        "#ifndef AGX_APPLE9_VIR_TABLE_H\n"
        "#define AGX_APPLE9_VIR_TABLE_H\n"
        "\n"
        '#include "agx_apple9_ir.h"\n'
        "\n"
        f"#define AGX_APPLE9_VIR_OPCODE_COUNT {len(opcodes)}u\n"
        f"#define AGX_APPLE9_FIXED_BYTES_COUNT {len(fixed_bytes)}u\n"
        f"#define AGX_APPLE9_I2F_COUNT {len(i2f)}u\n"
        f"#define AGX_APPLE9_F2I_COUNT {len(f2i)}u\n"
        f"#define AGX_APPLE9_FSPECIAL_COUNT {len(fspec)}u\n"
        f"#define AGX_APPLE9_MINMAX_COUNT {len(minmax)}u\n"
        f"#define AGX_APPLE9_BIT_UNARY_COUNT {len(bit_unary)}u\n"
        f"#define AGX_APPLE9_SUBGROUP_REDUCE_COUNT {len(SUBGROUP_REDUCE_OPS)}u\n"
        f"#define AGX_APPLE9_SUBGROUP_SHUFFLE_COUNT {len(SUBGROUP_SHUFFLE_MODES)}u\n"
        f"#define AGX_APPLE9_WORKGROUP_BARRIER_COUNT {len(WORKGROUP_BARRIER_MODES)}u\n"
        f"#define AGX_APPLE9_DEVICE_FENCE_HW_COUNT {len(DEVICE_FENCE_MODES)}u\n"
        f"#define AGX_APPLE9_TEXTURE_DIM_COUNT {TEX_DIM_COUNT}u\n"
        f"#define AGX_APPLE9_TEXTURE_MODE_INVALID {TEXTURE_MODE_INVALID:#06x}u\n"
        f"#define AGX_APPLE9_TEXTURE_OFFSET_PAIR_COUNT {len(TEXTURE_OFFSET_PAIRS)}u\n"
        "\n"
        "enum agx_apple9_texture_mode_kind {\n"
        "   AGX_APPLE9_TEX_MODE_IMPLICIT = 0,\n"
        "   AGX_APPLE9_TEX_MODE_EXPLICIT_LOD = 1,\n"
        "   AGX_APPLE9_TEX_MODE_BIAS = 2,\n"
        "   AGX_APPLE9_TEX_MODE_GRAD = 3,\n"
        "   AGX_APPLE9_TEX_MODE_KIND_COUNT = 4,\n"
        "};\n"
        "\n"
        "struct agx_apple9_fixed_bytes_desc {\n"
        "   uint8_t length;\n"
        "   uint8_t bytes[6];\n"
        "};\n"
        "\n"
        "struct agx_apple9_i2f_desc {\n"
        "   uint8_t b6_type_bits;\n"
        "   uint8_t b7;\n"
        "};\n"
        "\n"
        "struct agx_apple9_f2i_desc {\n"
        "   bool wide;\n"
        "   uint8_t b7;\n"
        "   uint8_t b8;\n"
        "};\n"
        "\n"
        "struct agx_apple9_fspecial_desc {\n"
        "   uint8_t family;\n"
        "   uint8_t function;\n"
        "   uint8_t precision;\n"
        "   uint8_t rounding;\n"
        "   bool reciprocal;\n"
        "   bool is_half_op;\n"
        "   bool wide_factor;\n"
        "};\n"
        "\n"
        "struct agx_apple9_minmax_desc {\n"
        "   uint8_t select;\n"
        "   bool floating;\n"
        "};\n"
        "\n"
        "struct agx_apple9_bit_unary_desc {\n"
        "   uint8_t b0;\n"
        "   uint8_t b1;\n"
        "   bool uniform_alt_fmt;\n"
        "};\n"
        "\n"
        "struct agx_apple9_subgroup_reduce_desc {\n"
        "   uint8_t b0;\n"
        "   uint8_t b1;\n"
        "   uint8_t width_mask;\n"
        "   bool prefix_supported;\n"
        "   uint8_t b6_base;\n"
        "   uint8_t b6_32;\n"
        "   uint8_t b7_base;\n"
        "   uint8_t b7_disc;\n"
        "   uint8_t b7_prefix;\n"
        "   uint8_t b7_s16;\n"
        "};\n"
        "\n"
        "struct agx_apple9_private_mem_fmt {\n"
        "   uint8_t fmt;\n"
        "   uint8_t shift;\n"
        "};\n"
        "\n"
        "struct agx_apple9_shared_mem_fmt {\n"
        "   uint8_t width_tag;\n"
        "   uint8_t load_lo;\n"
        "   uint8_t store_lo;\n"
        "   uint8_t load_hi;\n"
        "};\n"
        "\n"
        "struct agx_apple9_subgroup_shuffle_desc {\n"
        "   uint8_t b0;\n"
        "   uint8_t b1;\n"
        "};\n"
        "\n"
        "struct agx_apple9_workgroup_barrier_desc {\n"
        "   uint8_t b3;\n"
        "   uint8_t b4;\n"
        "};\n"
        "\n"
        "struct agx_apple9_device_fence_desc {\n"
        "   uint8_t b2_base;\n"
        "   uint8_t b3;\n"
        "   uint8_t b4;\n"
        "   bool uses_slot_mask;\n"
        "};\n"
        "\n"
        "struct agx_apple9_texture_offset_pair {\n"
        "   uint16_t mode;\n"
        "   uint16_t offset_mode;\n"
        "};\n"
        "\n"
        "extern const struct agx_apple9_vir_opcode_info\n"
        "   agx_apple9_vir_opcodes[AGX_APPLE9_VIR_OPCODE_COUNT];\n"
        "extern const struct agx_apple9_fixed_bytes_desc\n"
        "   agx_apple9_fixed_bytes_table[AGX_APPLE9_FIXED_BYTES_COUNT];\n"
        "extern const struct agx_apple9_i2f_desc\n"
        "   agx_apple9_i2f_table[AGX_APPLE9_I2F_COUNT];\n"
        "extern const struct agx_apple9_f2i_desc\n"
        "   agx_apple9_f2i_table[AGX_APPLE9_F2I_COUNT];\n"
        "extern const struct agx_apple9_fspecial_desc\n"
        "   agx_apple9_fspecial_table[AGX_APPLE9_FSPECIAL_COUNT];\n"
        "extern const struct agx_apple9_minmax_desc\n"
        "   agx_apple9_minmax_table[AGX_APPLE9_MINMAX_COUNT];\n"
        "extern const struct agx_apple9_bit_unary_desc\n"
        "   agx_apple9_bit_unary_table[AGX_APPLE9_BIT_UNARY_COUNT];\n"
        "extern const struct agx_apple9_subgroup_reduce_desc\n"
        "   agx_apple9_subgroup_reduce_table[AGX_APPLE9_SUBGROUP_REDUCE_COUNT];\n"
        f"extern const struct agx_apple9_private_mem_fmt\n"
        f"   agx_apple9_private_mem_formats[{len(PRIVATE_MEM_FORMATS)}];\n"
        f"extern const struct agx_apple9_shared_mem_fmt\n"
        f"   agx_apple9_shared_mem_formats[{len(SHARED_MEM_FORMATS)}];\n"
        "extern const struct agx_apple9_subgroup_shuffle_desc\n"
        "   agx_apple9_subgroup_shuffle_table[AGX_APPLE9_SUBGROUP_SHUFFLE_COUNT];\n"
        "extern const struct agx_apple9_workgroup_barrier_desc\n"
        "   agx_apple9_workgroup_barrier_table[AGX_APPLE9_WORKGROUP_BARRIER_COUNT];\n"
        "extern const struct agx_apple9_device_fence_desc\n"
        "   agx_apple9_device_fence_table[AGX_APPLE9_DEVICE_FENCE_HW_COUNT];\n"
        "extern const uint16_t agx_apple9_texture_modes\n"
        "   [AGX_APPLE9_TEX_MODE_KIND_COUNT][AGX_APPLE9_TEXTURE_DIM_COUNT][2][2][2];\n"
        "extern const uint16_t agx_apple9_texture_fetch_modes[AGX_APPLE9_TEXTURE_DIM_COUNT];\n"
        "extern const uint16_t agx_apple9_texture_ms_modes[AGX_APPLE9_TEXTURE_DIM_COUNT];\n"
        "extern const struct agx_apple9_texture_offset_pair\n"
        "   agx_apple9_texture_offset_pairs[AGX_APPLE9_TEXTURE_OFFSET_PAIR_COUNT];\n"
        "\n"
        "#endif\n"
    )


def render_vir_source(opcodes: tuple[VirOpcode, ...]) -> str:
    family_indices, fixed_bytes, i2f, f2i, fspec, minmax, bit_unary = _build_family_tables(opcodes)

    lines = [
        "/*",
        " * Copyright 2026 The Asahi Linux Contributors",
        " * SPDX-License-Identifier: MIT",
        " *",
        " * Generated by agx_apple9_isa.py -- DO NOT EDIT.",
        " */",
        "",
        '#include "agx_apple9_vir_table.h"',
        "",
        "#include <assert.h>",
        "",
        *[
            f'static_assert({op.enum_name} == {idx}u, "{op.enum_name} enum index mismatch");'
            for idx, op in enumerate(opcodes)
        ],
        "",
        *[
            f'static_assert({r[0]} == {idx}u, "{r[0]} enum index mismatch");'
            for idx, r in enumerate(SUBGROUP_REDUCE_OPS)
        ],
        *[
            f'static_assert({r[0]} == {idx}u, "{r[0]} enum index mismatch");'
            for idx, r in enumerate(SUBGROUP_SHUFFLE_MODES)
        ],
        *[
            f'static_assert({r[0]} == {idx}u, "{r[0]} enum index mismatch");'
            for idx, r in enumerate(WORKGROUP_BARRIER_MODES)
        ],
        *[
            f'static_assert({r[0]} == {idx}u, "{r[0]} enum index mismatch");'
            for idx, r in enumerate(DEVICE_FENCE_MODES)
        ],
        f'static_assert(AGX_APPLE9_FENCE_COMPILER_BARRIER == {len(DEVICE_FENCE_MODES)}u,',
        '              "AGX_APPLE9_FENCE_COMPILER_BARRIER enum index mismatch");',
        "",
        "const struct agx_apple9_vir_opcode_info agx_apple9_vir_opcodes[AGX_APPLE9_VIR_OPCODE_COUNT] = {",
    ]

    for op in opcodes:
        fields = [
            f'.name = "{op.name}"',
            f".kind = {op.kind}",
            f".family = {op.family}",
            f".fixed_encoding = {op.fixed_encoding or 'AGX_APPLE9_ENC_PSEUDO'}",
        ]
        fidx = family_indices[op.enum_name]
        if fidx:
            fields.append(f".family_index = {fidx}")
        if op.arity == ARITY_VAR:
            fields.append(".arity = AGX_APPLE9_VIR_ARITY_VARIABLE")
        else:
            fields.append(f".arity = {op.arity}")
        if op.inline_uniform_mask:
            fields.append(f".inline_uniform_mask = {op.inline_uniform_mask:#x}")
        if op.inline_immediate_mask:
            fields.append(f".inline_immediate_mask = {op.inline_immediate_mask:#x}")
        if op.half_src_mask:
            fields.append(f".half_src_mask = {op.half_src_mask:#x}")
        if op.half_src_hi_mask:
            fields.append(f".half_src_hi_mask = {op.half_src_hi_mask:#x}")
        if op.half_src_sext_mask:
            fields.append(f".half_src_sext_mask = {op.half_src_sext_mask:#x}")
        if op.props:
            fields.append(f".props = {_or_expr(op.props)}")
        lines.append(f"   [{op.enum_name}] = {{ " + ", ".join(fields) + " },")
    lines.append("};")
    lines.append("")

    lines.append("const struct agx_apple9_fixed_bytes_desc agx_apple9_fixed_bytes_table[AGX_APPLE9_FIXED_BYTES_COUNT] = {")
    for idx, (ename, fb) in enumerate(fixed_bytes):
        bstr = ", ".join(f"{b:#04x}" for b in fb.bytes)
        lines.append(f"   [{idx}] = {{ .length = {len(fb.bytes)}, .bytes = {{ {bstr} }} }}, /* {ename} */")
    lines.append("};")
    lines.append("")

    lines.append("const struct agx_apple9_i2f_desc agx_apple9_i2f_table[AGX_APPLE9_I2F_COUNT] = {")
    for idx, (ename, p) in enumerate(i2f):
        lines.append(f"   [{idx}] = {{ .b6_type_bits = {p.b6_type_bits:#04x}, .b7 = {p.b7:#04x} }}, /* {ename} */")
    lines.append("};")
    lines.append("")

    lines.append("const struct agx_apple9_f2i_desc agx_apple9_f2i_table[AGX_APPLE9_F2I_COUNT] = {")
    for idx, (ename, p) in enumerate(f2i):
        w = "true" if p.wide else "false"
        lines.append(f"   [{idx}] = {{ .wide = {w}, .b7 = {p.b7:#04x}, .b8 = {p.b8:#04x} }}, /* {ename} */")
    lines.append("};")
    lines.append("")

    lines.append("const struct agx_apple9_fspecial_desc agx_apple9_fspecial_table[AGX_APPLE9_FSPECIAL_COUNT] = {")
    for idx, (ename, p) in enumerate(fspec):
        lines.append(
            f"   [{idx}] = {{ .family = {p.family}, .function = {p.function}, "
            f".precision = {p.precision:#04x}, .rounding = {p.rounding:#04x}, "
            f".reciprocal = {'true' if p.reciprocal else 'false'}, "
            f".is_half_op = {'true' if p.is_half_op else 'false'}, "
            f".wide_factor = {'true' if p.wide_factor else 'false'} }}, /* {ename} */"
        )
    lines.append("};")
    lines.append("")

    lines.append("const struct agx_apple9_minmax_desc agx_apple9_minmax_table[AGX_APPLE9_MINMAX_COUNT] = {")
    for idx, (ename, p) in enumerate(minmax):
        lines.append(
            f"   [{idx}] = {{ .select = {p.select}, .floating = {'true' if p.floating else 'false'} }}, /* {ename} */"
        )
    lines.append("};")
    lines.append("")

    lines.append("const struct agx_apple9_bit_unary_desc agx_apple9_bit_unary_table[AGX_APPLE9_BIT_UNARY_COUNT] = {")
    for idx, (ename, p) in enumerate(bit_unary):
        lines.append(
            f"   [{idx}] = {{ .b0 = {p.b0:#04x}, .b1 = {p.b1:#04x}, "
            f".uniform_alt_fmt = {'true' if p.uniform_alt_fmt else 'false'} }}, /* {ename} */"
        )
    lines.append("};")
    lines.append("")

    lines.append("const struct agx_apple9_subgroup_reduce_desc agx_apple9_subgroup_reduce_table[AGX_APPLE9_SUBGROUP_REDUCE_COUNT] = {")
    for ename, b0, b1, widths, prefix, b6_base, b6_32, b7_base, b7_disc, b7_prefix, b7_s16 in SUBGROUP_REDUCE_OPS:
        lines.append(
            f"   [{ename}] = {{ .b0 = {b0:#04x}, .b1 = {b1:#04x}, "
            f".width_mask = {_or_expr(widths)}, .prefix_supported = {'true' if prefix else 'false'}, "
            f".b6_base = {b6_base:#04x}, .b6_32 = {b6_32:#04x}, "
            f".b7_base = {b7_base:#04x}, .b7_disc = {b7_disc:#04x}, "
            f".b7_prefix = {b7_prefix:#04x}, .b7_s16 = {b7_s16:#04x} }},"
        )
    lines.append("};")
    lines.append("")

    lines.append(f"const struct agx_apple9_private_mem_fmt agx_apple9_private_mem_formats[{len(PRIVATE_MEM_FORMATS)}] = {{")
    for fmt_b, sh in PRIVATE_MEM_FORMATS:
        lines.append(f"   {{ .fmt = {fmt_b:#04x}, .shift = {sh} }},")
    lines.append("};")
    lines.append("")

    lines.append(f"const struct agx_apple9_shared_mem_fmt agx_apple9_shared_mem_formats[{len(SHARED_MEM_FORMATS)}] = {{")
    for wtag, llo, slo, lhi in SHARED_MEM_FORMATS:
        lines.append(
            f"   {{ .width_tag = {wtag:#04x}, .load_lo = {llo:#04x}, "
            f".store_lo = {slo:#04x}, .load_hi = {lhi:#04x} }},"
        )
    lines.append("};")
    lines.append("")

    lines.append("const struct agx_apple9_subgroup_shuffle_desc agx_apple9_subgroup_shuffle_table[AGX_APPLE9_SUBGROUP_SHUFFLE_COUNT] = {")
    for ename, b0, b1 in SUBGROUP_SHUFFLE_MODES:
        lines.append(f"   [{ename}] = {{ .b0 = {b0:#04x}, .b1 = {b1:#04x} }},")
    lines.append("};")
    lines.append("")

    lines.append("const struct agx_apple9_workgroup_barrier_desc agx_apple9_workgroup_barrier_table[AGX_APPLE9_WORKGROUP_BARRIER_COUNT] = {")
    for ename, b3, b4 in WORKGROUP_BARRIER_MODES:
        lines.append(f"   [{ename}] = {{ .b3 = {b3:#04x}, .b4 = {b4:#04x} }},")
    lines.append("};")
    lines.append("")

    lines.append("const struct agx_apple9_device_fence_desc agx_apple9_device_fence_table[AGX_APPLE9_DEVICE_FENCE_HW_COUNT] = {")
    for ename, b2, b3, b4, mask in DEVICE_FENCE_MODES:
        lines.append(
            f"   [{ename}] = {{ .b2_base = {b2:#04x}, .b3 = {b3:#04x}, .b4 = {b4:#04x}, "
            f".uses_slot_mask = {'true' if mask else 'false'} }},"
        )
    lines.append("};")
    lines.append("")

    # Build dense 5D texture mode table initialized to AGX_APPLE9_TEXTURE_MODE_INVALID.
    tex_grid: list[list[list[list[list[int]]]]] = [
        [[[[TEXTURE_MODE_INVALID, TEXTURE_MODE_INVALID] for _ in range(2)] for _ in range(2)]
         for _ in range(TEX_DIM_COUNT)]
        for _ in range(len(TEX_KIND_NAMES))
    ]
    for kind, dim, shadow, min_lod, base_mode, ofs_mode in TEXTURE_MODES:
        s = 1 if shadow else 0
        m = 1 if min_lod else 0
        if base_mode is not None:
            tex_grid[kind][dim][s][m][0] = base_mode
        if ofs_mode is not None:
            tex_grid[kind][dim][s][m][1] = ofs_mode

    lines.append(
        "const uint16_t agx_apple9_texture_modes"
        "[AGX_APPLE9_TEX_MODE_KIND_COUNT][AGX_APPLE9_TEXTURE_DIM_COUNT][2][2][2] = {"
    )
    for k_idx, k_name in enumerate(TEX_KIND_NAMES):
        lines.append(f"   [{k_name}] = {{")
        for dim in range(TEX_DIM_COUNT):
            cells = []
            for s in range(2):
                s_cells = []
                for m in range(2):
                    v0, v1 = tex_grid[k_idx][dim][s][m]
                    s_cells.append(f"{{ {v0:#06x}, {v1:#06x} }}")
                cells.append("{ " + ", ".join(s_cells) + " }")
            lines.append(f"      [{dim}] = {{ " + ", ".join(cells) + " },")
        lines.append("   },")
    lines.append("};")
    lines.append("")

    fetch_vals = ", ".join(
        f"{TEXTURE_FETCH_MODES.get(d, TEXTURE_MODE_INVALID):#06x}" for d in range(TEX_DIM_COUNT)
    )
    ms_vals = ", ".join(
        f"{TEXTURE_MS_MODES.get(d, TEXTURE_MODE_INVALID):#06x}" for d in range(TEX_DIM_COUNT)
    )
    lines.append(f"const uint16_t agx_apple9_texture_fetch_modes[AGX_APPLE9_TEXTURE_DIM_COUNT] = {{ {fetch_vals} }};")
    lines.append(f"const uint16_t agx_apple9_texture_ms_modes[AGX_APPLE9_TEXTURE_DIM_COUNT] = {{ {ms_vals} }};")
    lines.append("")

    lines.append(
        "const struct agx_apple9_texture_offset_pair "
        "agx_apple9_texture_offset_pairs[AGX_APPLE9_TEXTURE_OFFSET_PAIR_COUNT] = {"
    )
    for mode, ofs_mode in TEXTURE_OFFSET_PAIRS:
        lines.append(f"   {{ .mode = {mode:#06x}, .offset_mode = {ofs_mode:#06x} }},")
    lines.append("};")
    lines.append("")
    return "\n".join(lines)


# =============================================================================
# Declarative Bitfield Instruction Packing (generates agx_apple9_pack.h)
# =============================================================================


@dataclass(frozen=True)
class BitField:
    name: str
    slices: tuple[tuple[int, int], ...]  # ((bit_offset, width), ...) LSB -> MSB
    overlay: bool = False


@dataclass(frozen=True)
class PackFormat:
    name: str
    length: int
    fixed: dict[int, int]
    fields: tuple[BitField, ...]


@dataclass(frozen=True)
class ScatteredLayout:
    name: str
    dst_hi: int
    lo: tuple[int, ...]
    cache: tuple[int, ...]
    disc: tuple[int, ...]
    file: tuple[int, ...]
    hi: tuple[int, ...]


@dataclass(frozen=True)
class VirPackRule:
    op: str
    length: int
    fixed: dict[int, int]
    fields: tuple[tuple[BitField, str], ...]
    enc: str | None = None
    nr_srcs: int | str | None = None
    has_dest: bool | None = None
    check_no_dest: bool = False
    dest_comps: int | None = None
    dest_max: str | int | None = None
    dest_contig: bool = False
    src_max: str | int | tuple[str | int, ...] | None = None
    src_contig: tuple[tuple[int, int], ...] = ()
    src_align: tuple[tuple[int, int], ...] = ()
    imm_max: str | int | None = None
    imm_in: tuple[int, ...] | None = None
    prod_slot: bool = False
    guard: str | None = None
    dep_layout: str | None = None


def _bf(name: str, bit: int, width: int, *, overlay: bool = False) -> BitField:
    return BitField(name=name, slices=((bit, width),), overlay=overlay)


def _sbf(name: str, *slices: tuple[int, int], overlay: bool = False) -> BitField:
    return BitField(name=name, slices=tuple(slices), overlay=overlay)


def _pfmt(name: str, length: int, fixed: dict[int, int], *fields: BitField) -> PackFormat:
    return PackFormat(name=name, length=length, fixed=fixed, fields=fields)


def _fb(bit_or_bf: int | BitField, width_or_expr: int | str, expr: str | None = None,
        *, overlay: bool = False) -> tuple[BitField, str]:
    if isinstance(bit_or_bf, BitField):
        assert isinstance(width_or_expr, str) and expr is None
        return (bit_or_bf, width_or_expr)
    assert isinstance(width_or_expr, int) and isinstance(expr, str)
    return (BitField(f"f{bit_or_bf}", ((bit_or_bf, width_or_expr),), overlay), expr)


# Reusable named bitfields shared across Apple9 instruction families.
BF_DST_LIN = _bf("dst", 25, 7)
BF_SRC0_LIN = _bf("src0", 42, 7)
BF_DST_SCAT_LO = _sbf("dst", (4, 4), (22, 2))
BF_DST_SCAT44 = _sbf("dst", (4, 4), (22, 2), (44, 1))
BF_DST_SCAT60 = _sbf("dst", (4, 4), (22, 2), (60, 1))
BF_SLOT0_29 = _bf("slot0", 29, 3)

# Declarative scattered-GPR ALU slot layouts (compact 2-src & wide 3/4-src).
SCATTERED_LAYOUTS: tuple[ScatteredLayout, ...] = (
    ScatteredLayout("scat2", 44, (9, 25), (15, 31), (19, 20), (39, 41), (40, 42)),
    ScatteredLayout("scat4", 60, (9, 25, 41, 73), (15, 31, 47, 79),
                    (19, 20, 39, 71), (55, 57, 37, 69), (56, 58, 38, 70)),
)

# Standalone declarative bitfield layouts called from C packers.
PACK_FORMATS: tuple[PackFormat, ...] = (
    _pfmt("device_load", 14, {0: 0x67, 2: 0x44, 11: 0x40},
          _bf("has_next", 20, 1), BF_DST_LIN, _bf("binding", 32, 8), _bf("enc_idx", 40, 8),
          _bf("has_idx", 53, 1), _bf("fmt", 64, 6), _bf("slot0", 70, 3), _bf("tail", 96, 8)),
    _pfmt("device_store_raw", 14, {0: 0xE7, 2: 0x54, 6: 0x20},
          _bf("data", 25, 7), _bf("binding", 32, 8), _bf("index", 40, 8),
          _bf("release_idx", 48, 1), _bf("b8", 64, 8), _bf("b11", 88, 8), _bf("tail", 96, 8)),
    _pfmt("device_atomic_raw", 14, {0: 0x67, 1: 0x01, 2: 0x54, 7: 0x80, 12: 0x40, 13: 0x02},
          _bf("binding", 40, 7), _bf("data", 47, 7), _bf("index", 55, 7),
          _bf("ret_tag", 73, 1), _bf("op", 97, 5)),
    _pfmt("i2f", 8, {0: 0xA7, 1: 0x07, 2: 0x54, 4: 0x03, 6: 0x80},
          BF_DST_LIN, BF_SRC0_LIN, _bf("b6_type", 50, 2), _bf("disc", 53, 1), _bf("b7", 56, 8)),
    _pfmt("f2i", 10, {0: 0x27, 1: 0x07, 2: 0x54, 4: 0x03, 6: 0x90},
          BF_DST_LIN, BF_SRC0_LIN, _bf("live", 49, 1), _bf("wide", 50, 1),
          _bf("disc", 53, 1), _bf("b7", 56, 8), _bf("b8", 64, 8)),
    _pfmt("bit_unary", 8, {2: 0x54, 4: 0x02, 6: 0x4C, 7: 0x04},
          _bf("b0", 0, 8), _bf("b1", 8, 8), BF_DST_LIN, BF_SRC0_LIN, _bf("live", 49, 1), _bf("disc", 52, 1)),
    _pfmt("fspecial", 10, {0: 0x2F, 2: 0x54},
          _bf("family", 7, 1), _bf("func", 8, 8), BF_DST_LIN, _bf("imm", 32, 8),
          BF_SRC0_LIN, _bf("b6_hi", 49, 7), _bf("prec", 56, 8), _bf("round", 64, 8)),
    _pfmt("shift_arith", 10, {0: 0xA7, 1: 0x01, 2: 0x54, 4: 0x02, 7: 0x18, 8: 0x62},
          BF_DST_LIN, BF_SRC0_LIN, _bf("is_imm", 61, 1), _bf("disc0", 62, 1),
          _bf("disc1", 63, 1), _bf("is_var", 71, 1)),
    _pfmt("shift_log", 12, {0: 0x27, 2: 0x54, 4: 0x02, 8: 0xF0, 9: 0x10, 10: 0x01},
          _bf("is_ushr", 7, 1), BF_DST_LIN, BF_SRC0_LIN, _bf("disc0", 72, 1),
          _bf("disc1", 73, 1), _bf("is_var", 82, 1), _bf("width", 84, 6)),
    _pfmt("float2_imm", 8, {0: 0x09, 2: 0x34, 3: 0x01, 4: 0x80},
          BF_DST_SCAT44, _bf("enc", 8, 8), _bf("op_mul", 16, 1), _bf("sign", 19, 1),
          _bf("ext", 32, 1), _bf("low", 35, 1), _sbf("src", (25, 6), (42, 1)),
          _bf("neg0", 43, 1), _bf("live", 31, 1), _bf("disc", 20, 1, overlay=True), _bf("sat", 57, 1)),
    _pfmt("pred_cmp", 10, {0: 0x0A, 2: 0x22},
          _bf("inv", 4, 1), _bf("bank", 5, 3), _bf("w0", 8, 1), _bf("s0_lo", 9, 6),
          _bf("ext", 16, 1), _bf("d0", 19, 1), _bf("d1", 20, 1), _bf("w1", 24, 1),
          _bf("s1_lo", 25, 6), _bf("b4", 32, 8), _bf("b6", 48, 8)),
    _pfmt("tex_base", 14, {0: 0x05, 1: 0x80, 2: 0x0C, 3: 0xA0, 4: 0x90, 12: 0x01},
          _sbf("dst", (3, 5), (22, 1)), _sbf("coord", (8, 3), (24, 2)),
          _sbf("tex", (71, 1), (11, 4), (68, 3)), _sbf("samp", (72, 1), (32, 4)),
          _bf("coh", 30, 1), _bf("gather", 26, 1), _sbf("sel", (27, 2), (37, 1), (86, 1)),
          _bf("tag_lo", 42, 3), _bf("tag_hi", 45, 3),
          _bf("mode", 48, 16), _bf("b10", 80, 6), _bf("b11", 88, 8)),
)

# Declarative in-place bitfield patches (overlay writes on an existing instruction buffer).
PACK_PATCHES: tuple[PackFormat, ...] = (
    _pfmt("tex_offset", 14, {},
          _bf("x", 75, 4, overlay=True), _sbf("y", (79, 1), (105, 3), overlay=True),
          _sbf("z", (108, 3), (21, 1), overlay=True)),
    _pfmt("tex_bindless_tex", 20, {},
          _bf("dst_hi", 153, 1, overlay=True), _sbf("reg2", (11, 4), (68, 3), (122, 1), overlay=True),
          _bf("uni", 71, 1, overlay=True), _bf("disc", 123, 1, overlay=True)),
    _pfmt("tex_bindless_samp", 20, {},
          _sbf("reg2", (32, 4), (65, 3), (116, 1), overlay=True),
          _bf("uni", 72, 1, overlay=True), _bf("disc", 117, 1, overlay=True)),
)

# Declarative single-pass VIR packing rules (validated against VIR_OPCODES & ENCODINGS).
_BLK_MODE = (
    "(I->texture_dimension == 2 ? (I->texture_multisampled ? 0x028u : 0x528u) : "
    "(I->texture_multisampled ? 0x228u : 0x5a8u)) | (I->block_store_sample_zero ? 0x40u : 0u)"
)
_SR_OP = "(I->immediate & 0xffu)"
_SR_D = f"agx_apple9_subgroup_reduce_table[{_SR_OP}]"
_SR_32 = "!(I->immediate & AGX_APPLE9_SUBGROUP_REDUCE_16BIT)"
_IMG_DIM = "(I->texture_dimension == 3 ? 0x08u : I->texture_dimension == 1 ? 0x0cu : 0x04u)"
_IMG_SLOT = "((I->producer_scoreboard_slot ? I->producer_scoreboard_slot : AGX_APPLE9_SCOREBOARD_SLOT_1) - 1u)"
_IMG_COMMON_GUARD = (
    "I->immediate <= 1 && (!I->memory_bits || I->memory_bits == 16 || I->memory_bits == 32) && "
    "I->texture_dimension <= 3 && "
    "I->producer_scoreboard_slot <= AGX_APPLE9_SCOREBOARD_SLOT_6"
)
_IMG_FIXED = {0: 0xD7, 1: 0x10, 2: 0x54, 8: 0x20, 12: 0x88, 13: 0x08, 14: 0x09}
_IMG_BASE_FIELDS = (
    _fb(25, 8, "s0"),
    _fb(46, 1, "I->texture_dimension != 2"),
    _fb(72, 8, _IMG_DIM), _fb(96, 3, _IMG_SLOT),
    _fb(105, 1, "!I->memory_coherent"),
    _fb(108, 1, "(I->memory_bits ? I->memory_bits : 32) == 32"),
    _fb(109, 1, "!I->immediate"),
)
_FENCE_D = "agx_apple9_device_fence_table[I->immediate]"
_FENCE_MASK = f"({_FENCE_D}.uses_slot_mask ? ((I->fence_slot_mask & 0x3fu) ? (I->fence_slot_mask & 0x3fu) : 0x01u) : 0u)"
_UNPACK_16 = "((I->immediate & 0xffu) == AGX_APPLE9_UNPACK_UNORM16 || (I->immediate & 0xffu) == AGX_APPLE9_UNPACK_SNORM16)"
_UNPACK_8 = ("((I->immediate & 0xffu) == AGX_APPLE9_UNPACK_SRGB8 || (I->immediate & 0xffu) == AGX_APPLE9_UNPACK_SRGB8_LINEAR || "
             "(I->immediate & 0xffu) == AGX_APPLE9_UNPACK_UNORM8 || (I->immediate & 0xffu) == AGX_APPLE9_UNPACK_SNORM8)")
_UNPACK_MODE_OK = f"({_UNPACK_8} || (!(I->immediate & AGX_APPLE9_UNPACK_HIGH_HALF) && {_UNPACK_16}))"
_UNPACK_FIELDS = (
    _fb(BF_DST_LIN, "dst"), _fb(41, 1, "!!(I->immediate & AGX_APPLE9_UNPACK_HIGH_HALF)"),
    _fb(BF_SRC0_LIN, "s0"), _fb(49, 1, "live0"), _fb(51, 1, _UNPACK_16),
    _fb(52, 1, "!live0"), _fb(60, 3, "I->immediate & 0xffu"),
)

VIR_PACK_RULES: tuple[VirPackRule, ...] = (
    VirPackRule("ENTRY_REG", 0, {}, (), enc="AGX_APPLE9_ENC_PSEUDO", nr_srcs=0, has_dest=True,
                dest_max=256, imm_max="AGX_APPLE9_GPR_COUNT - 1"),
    VirPackRule("DEVICE_FENCE", 0, {}, (), enc="AGX_APPLE9_ENC_PSEUDO", nr_srcs=0, check_no_dest=True,
                guard="I->immediate == AGX_APPLE9_FENCE_COMPILER_BARRIER && I->fence_slot_mask == 0"),
    VirPackRule("DEVICE_FENCE", 6, {0: 0x07, 1: 0x04},
                (_fb(_sbf("m", (12, 4), (16, 2)), _FENCE_MASK),
                 _fb(18, 6, f"{_FENCE_D}.b2_base >> 2"),
                 _fb(24, 8, f"{_FENCE_D}.b3"), _fb(32, 8, f"{_FENCE_D}.b4")),
                enc="AGX_APPLE9_ENC_DEVICE_FENCE", nr_srcs=0, check_no_dest=True,
                imm_max="AGX_APPLE9_DEVICE_FENCE_HW_COUNT - 1",
                guard=f"{_FENCE_D}.uses_slot_mask ? !(I->fence_slot_mask & ~BITFIELD_MASK(6)) : !I->fence_slot_mask"),
    VirPackRule("WAIT", 2, {0: 0x06}, (_fb(10, 6, "I->immediate"),), check_no_dest=True,
                guard="I->immediate >= 1 && I->immediate <= BITFIELD_MASK(6)"),
    VirPackRule("EXEC_MASK_PUSH", 4, {0: 0x0F, 1: 0x05, 2: 0x54},
                (_fb(24, 8, "(I->immediate & 0xffu) | ((I->immediate & AGX_APPLE9_EXEC_MASK_INVERT) ? 0x20u : 0u)"),),
                guard="!(I->immediate & ~(0xffu | AGX_APPLE9_EXEC_MASK_INVERT)) && "
                      "(I->immediate & 0xffu) >= AGX_APPLE9_EXEC_MASK_SOURCE(0) && "
                      "(I->immediate & 0xffu) <= AGX_APPLE9_EXEC_MASK_SOURCE(7) && "
                      "(((I->immediate & 0xffu) - AGX_APPLE9_EXEC_MASK_SOURCE(0)) % 4) == 0"),
    VirPackRule("LOOP_MASK_UPDATE", 4, {0: 0x8F, 1: 0x04, 2: 0x54}, (_fb(24, 8, "I->immediate"),), imm_max=255),
    VirPackRule("BREAK_MASK_UNWIND", 6, {0: 0x8F, 1: 0x05, 2: 0x54},
                (_fb(24, 8, "AGX_APPLE9_BREAK_SCOPE_TAG(I->immediate)"),
                 _fb(40, 8, "AGX_APPLE9_BREAK_PREDICATE_BANK(I->immediate)")),
                guard="AGX_APPLE9_BREAK_SCOPE_TAG(I->immediate) >= 2 && "
                      "AGX_APPLE9_BREAK_SCOPE_TAG(I->immediate) <= UINT8_MAX && "
                      "AGX_APPLE9_BREAK_PREDICATE_BANK(I->immediate) >= 1 && "
                      "AGX_APPLE9_BREAK_PREDICATE_BANK(I->immediate) < AGX_APPLE9_PREDICATE_BANK_COUNT"),
    VirPackRule("WORKGROUP_BARRIER", 6, {0: 0x07, 1: 0x04, 2: 0x54},
                (_fb(24, 8, "agx_apple9_workgroup_barrier_table[I->immediate].b3"),
                 _fb(32, 8, "agx_apple9_workgroup_barrier_table[I->immediate].b4")),
                check_no_dest=True, imm_max="AGX_APPLE9_WORKGROUP_BARRIER_COUNT - 1"),
    VirPackRule("ITER_FLAT", 6, {0: 0x1F, 1: 0x03, 2: 0x54},
                (_fb(24, 7, "dst"), _fb(31, 9, "I->immediate"), _fb(40, 8, "slot0")),
                dest_comps=3, dest_max="AGX_APPLE9_GPR_COUNT - 2",
                imm_max="AGX_APPLE9_MAX_VARYING_COMPONENTS", prod_slot=True),
    VirPackRule("ITER", 10, {0: 0x2F, 1: 0x05, 2: 0x54, 4: 0x03, 7: 0x02, 8: 0x10},
                (_fb(BF_DST_LIN, "dst"), _fb(41, 7, "I->immediate")),
                enc="AGX_APPLE9_ENC_ITER", nr_srcs=0, imm_max="AGX_APPLE9_MAX_VARYING_COMPONENTS + 3"),
    VirPackRule("ITER", 10, {0: 0x2F, 1: 0x05, 2: 0x54, 4: 0x03, 7: 0x02},
                (_fb(BF_DST_LIN, "dst"), _fb(41, 7, "I->immediate"),
                 _fb(48, 8, "s0"), _fb(64, 8, "live0 ? 0x08u : 0x20u")),
                enc="AGX_APPLE9_ENC_ITER_COORD", nr_srcs=1, imm_max="AGX_APPLE9_MAX_VARYING_COMPONENTS + 3"),
    VirPackRule("INTERPOLATION_POSITION", 8, {0: 0xAF, 1: 0x04, 2: 0x54, 4: 0x03, 6: 0x0A, 7: 0x01},
                (_fb(BF_DST_LIN, "dst"), _fb(41, 1, "!!(I->src_hi_mask & 1u)"),
                 _fb(BF_SRC0_LIN, "s0"), _fb(57, 1, "I->immediate")), imm_max=1),
    VirPackRule("DERIVATIVE", 10, {0: 0x37, 1: 0x05, 2: 0x54, 4: 0x03, 6: 0x90, 7: 0x40},
                (_fb(9, 1, "I->immediate"), _fb(BF_DST_LIN, "dst"), _fb(BF_SRC0_LIN, "s0"),
                 _fb(49, 1, "live0"), _fb(58, 1, "I->saturate")), imm_max=1),
    VirPackRule("OBJECT_GRID_EXPORT", 8, {0: 0x57, 1: 0x06, 2: 0x54, 6: 0x48},
                (_fb(25, 8, "s0"),), check_no_dest=True, imm_max=0, src_max="AGX_APPLE9_PUBLICATION_COUNT"),
    VirPackRule("VARY_STORE", 8, {0: 0x57, 1: 0x06, 2: 0x54, 5: 0x40},
                (_fb(25, 8, "s0"), _fb(37, 9, "I->immediate")),
                imm_max="AGX_APPLE9_MAX_UVS_SLOTS - 1", src_max="AGX_APPLE9_PUBLICATION_COUNT"),
    VirPackRule("DEPTH_STORE", 6, {0: 0xD7, 1: 0x14, 2: 0x54},
                (_fb(25, 8, "s0"), _fb(40, 8, "I->immediate")),
                src_max=("AGX_APPLE9_PUBLICATION_COUNT - 1", "AGX_APPLE9_PUBLICATION_COUNT"),
                src_contig=((0, 2),), src_align=((0, 1),), imm_in=(1, 3, 7)),
    VirPackRule("COVERAGE", 6, {0: 0x57, 1: 0x04, 2: 0x54, 5: 0x01}, (_fb(25, 8, "s0"),),
                src_max="AGX_APPLE9_PUBLICATION_COUNT"),
    VirPackRule("TILE_ACCESS", 6, {0: 0x87, 1: 0x02, 2: 0x54}, (_fb(24, 16, "I->immediate"),),
                guard="I->immediate == 0x700 || I->immediate == 0xf00 || I->immediate == 0x600 || "
                      "(I->immediate & ~0xfcu) == 0x800 || I->immediate == 1"),
    VirPackRule("TILE_FENCE", 6, {0: 0x07, 1: 0x02, 2: 0x54}, (_fb(24, 16, "I->immediate"),),
                guard="(I->immediate == 0x300 || (I->immediate & ~0xfcu) == 0 || "
                      "(I->immediate & ~0xfcu) == 0x200 || I->immediate == 1) && "
                      "(I->scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE || "
                      "(I->block_store_fence && I->immediate == 0x300 && "
                      "I->scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_1))"),
    VirPackRule("TILE_LOAD", 12, {0: 0x67, 1: 0x0E, 2: 0x54, 6: 0x01, 7: 0x4E},
                (_fb(BF_DST_LIN, "dst"), _fb(41, 6, "I->immediate"), _fb(63, 3, "slot0")),
                enc="AGX_APPLE9_ENC_TILE_LOAD", nr_srcs=0, imm_max=63, prod_slot=True),
    VirPackRule("TILE_LOAD", 12, {0: 0x67, 1: 0x16, 2: 0x54, 7: 0x4E, 11: 0x10},
                (_fb(BF_DST_LIN, "dst"), _fb(32, 8, "s0"), _fb(41, 6, "I->immediate"),
                 _fb(48, 8, "I->tile_sample_mask"), _fb(63, 3, "slot0")),
                enc="AGX_APPLE9_ENC_TILE_LOAD_COORDS", nr_srcs=1, imm_max=63, prod_slot=True,
                guard="I->tile_sample_mask >= 1 && I->tile_sample_mask <= 15"),
    VirPackRule("TILE_LOAD", 12, {0: 0x67, 1: 0x06, 2: 0x54, 7: 0x4E, 11: 0x20},
                (_fb(BF_DST_LIN, "dst"), _fb(41, 6, "I->immediate"), _fb(48, 8, "s0 << 1"),
                 _fb(63, 3, "slot0"), _fb(69, 1, "!live0")),
                enc="AGX_APPLE9_ENC_TILE_LOAD_MASK", nr_srcs=1, imm_max=63, prod_slot=True,
                guard="I->tile_sample_mask == 0"),
    VirPackRule("TILE_STORE", 12, {0: 0xE7, 1: 0x06, 2: 0x54, 6: 0x01, 7: 0x4E},
                (_fb(25, 7, "s0"), _fb(41, 6, "I->immediate")),
                enc="AGX_APPLE9_ENC_TILE_STORE", nr_srcs=1, imm_max=63),
    VirPackRule("TILE_STORE", 12, {0: 0xE7, 1: 0x06, 2: 0x54, 7: 0x4E, 11: 0x08},
                (_fb(25, 7, "s0"), _fb(41, 6, "I->immediate"), _fb(48, 8, "s1 << 1"), _fb(67, 1, "!live1")),
                enc="AGX_APPLE9_ENC_TILE_STORE_MASK", nr_srcs=2, imm_max=63),
    VirPackRule("DEVICE_ATOMIC_RESULT", 8, {0: 0x0C, 1: 0x80, 2: 0x09, 3: 0x07, 5: 0x20},
                (_fb(BF_DST_SCAT60, "s0"), _fb(BF_SLOT0_29, "slot0")),
                check_no_dest=True, imm_max=0, prod_slot=True),
    VirPackRule("SPILL_STORE", 4, {0: 0x0B, 2: 0x01, 3: 0x02},
                (_fb(_sbf("w", (4, 4), (22, 2)), "I->immediate"),
                 _fb(_sbf("s", (9, 6), (28, 1)), "s0"), _fb(19, 1, "!live0")),
                check_no_dest=True, imm_max=63, prod_slot=True,
                guard="!(I->live_after_mask & ~1u) && I->producer_scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_1",
                dep_layout="AGX_APPLE9_DEPENDENCY_INDEX_29_31"),
    VirPackRule("SPILL_STORE", 10, {0: 0x0B, 1: 0x01, 2: 0x07, 4: 0x22},
                (_fb(_sbf("w", (4, 4), (22, 2), (44, 1), (50, 4)), "I->immediate"),
                 _fb(_sbf("s", (9, 6), (40, 1)), "s0"), _fb(19, 1, "!live0"), _fb(58, 3, "slot0")),
                check_no_dest=True, imm_max="AGX_APPLE9_SAVE_WORD_COUNT - 1", prod_slot=True,
                guard="!(I->live_after_mask & ~1u)"),
    VirPackRule("SPILL_LOAD", 4, {0: 0x0C, 1: 0x80, 3: 0x07},
                (_fb(BF_DST_SCAT_LO, "dst"), _fb(9, 6, "I->immediate"), _fb(BF_SLOT0_29, "slot0")),
                dest_max=64, imm_max=63, prod_slot=True,
                guard="I->scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE",
                dep_layout="AGX_APPLE9_DEPENDENCY_NONE"),
    VirPackRule("SPILL_LOAD", 8, {0: 0x0C, 1: 0x80, 2: 0x01, 3: 0x01},
                (_fb(BF_DST_SCAT60, "dst"), _fb(_sbf("w", (9, 6), (33, 4)), "I->immediate"),
                 _fb(BF_SLOT0_29, "slot0")),
                imm_max="AGX_APPLE9_FILL_WORD_COUNT - 1", prod_slot=True),
    VirPackRule("SUBGROUP_BALLOT", 10, {0: 0x17, 1: 0x07, 2: 0x54, 4: 0x03, 7: 0x18, 8: 0x22, 9: 0x12},
                (_fb(BF_DST_LIN, "dst"), _fb(BF_SRC0_LIN, "s0"), _fb(49, 1, "live0"), _fb(62, 1, "!live0")),
                imm_max=0, dest_comps=1),
    VirPackRule("SUBGROUP_REDUCE", 8, {2: 0x54, 4: 0x02},
                (_fb(0, 8, f"{_SR_D}.b0 & ((I->immediate & AGX_APPLE9_SUBGROUP_REDUCE_QUAD) ? ~0x08u : 0xffu)"),
                 _fb(8, 8, f"{_SR_D}.b1"), _fb(BF_DST_LIN, "dst"), _fb(BF_SRC0_LIN, "s0"),
                 _fb(49, 1, "live0"),
                 _fb(50, 6, f"({_SR_D}.b6_base | ({_SR_32} ? {_SR_D}.b6_32 : 0u)) >> 2"),
                 _fb(56, 8, f"{_SR_D}.b7_base | (live0 ? 0u : {_SR_D}.b7_disc) | "
                            f"({_SR_32} ? 0u : {_SR_D}.b7_s16) | "
                            f"((I->immediate & AGX_APPLE9_SUBGROUP_REDUCE_PREFIX) ? {_SR_D}.b7_prefix : 0u)")),
                dest_comps=1,
                guard=f"!(I->immediate & ~(0xffu | AGX_APPLE9_SUBGROUP_REDUCE_QUAD | "
                      f"AGX_APPLE9_SUBGROUP_REDUCE_PREFIX | AGX_APPLE9_SUBGROUP_REDUCE_16BIT)) && "
                      f"apple9_subgroup_reduce_valid((enum agx_apple9_subgroup_reduce_op){_SR_OP}, "
                      f"({_SR_32} ? 32 : 16), !!(I->immediate & AGX_APPLE9_SUBGROUP_REDUCE_PREFIX))"),
    VirPackRule("SUBGROUP_SHUFFLE", 10, {2: 0x54, 4: 0x02, 7: 0x2C},
                (_fb(0, 8, "agx_apple9_subgroup_shuffle_table[I->immediate].b0"),
                 _fb(8, 8, "agx_apple9_subgroup_shuffle_table[I->immediate].b1"),
                 _fb(BF_DST_LIN, "dst"), _fb(BF_SRC0_LIN, "s0"),
                 _fb(49, 5, "I->alu_src_value[1]"), _fb(66, 1, "!live0")),
                nr_srcs=1, dest_comps=1, imm_max="AGX_APPLE9_QUAD_SHUFFLE_XOR",
                guard="!I->alu_src_uniform_mask && I->alu_src_immediate_mask == BITFIELD_BIT(1) && I->alu_src_value[1] <= 31"),
    VirPackRule("SUBGROUP_SHUFFLE", 10, {2: 0x54, 4: 0x02, 7: 0x2C, 8: 0x10},
                (_fb(0, 8, "agx_apple9_subgroup_shuffle_table[I->immediate].b0"),
                 _fb(8, 8, "agx_apple9_subgroup_shuffle_table[I->immediate].b1"),
                 _fb(BF_DST_LIN, "dst"), _fb(BF_SRC0_LIN, "s0"),
                 _fb(50, 7, "s1"), _fb(66, 1, "!live0"), _fb(67, 1, "!live1")),
                nr_srcs=2, dest_comps=1, imm_max="AGX_APPLE9_QUAD_SHUFFLE_XOR",
                guard="!I->alu_src_uniform_mask && !I->alu_src_immediate_mask"),
    VirPackRule("SUBGROUP_ROTATE", 12, {0: 0xC7, 1: 0x06, 2: 0x54, 4: 0x02, 8: 0x14, 9: 0x80, 10: 0x02},
                (_fb(BF_DST_LIN, "dst"), _fb(BF_SRC0_LIN, "s0"), _fb(49, 5, "I->alu_src_value[2]"),
                 _fb(59, 7, "s1"), _fb(73, 1, "!live0"), _fb(77, 1, "!live1")),
                nr_srcs=2, dest_comps=1, imm_max=0,
                guard="!I->alu_src_uniform_mask && I->alu_src_immediate_mask == BITFIELD_BIT(2) && I->alu_src_value[2] <= 31"),
    VirPackRule("SUBGROUP_ROTATE", 12, {0: 0xC7, 1: 0x06, 2: 0x54, 4: 0x02, 8: 0x14, 9: 0x80, 10: 0x06},
                (_fb(BF_DST_LIN, "dst"), _fb(BF_SRC0_LIN, "s0"), _fb(50, 7, "s2"), _fb(59, 7, "s1"),
                 _fb(73, 1, "!live0"), _fb(74, 1, "!live2"), _fb(77, 1, "!live1")),
                nr_srcs=3, dest_comps=1, imm_max=0,
                guard="!I->alu_src_uniform_mask && !I->alu_src_immediate_mask"),
    VirPackRule("UNPACK_NORM", 8, {0: 0x17, 1: 0x04, 2: 0x54, 6: 0x04, 7: 0x8A}, _UNPACK_FIELDS,
                enc="AGX_APPLE9_ENC_UNPACK_NORM",
                dest_comps=2, dest_max="AGX_APPLE9_GPR_COUNT - 1", dest_contig=True,
                guard=f"!(I->immediate & ~(0xffu | AGX_APPLE9_UNPACK_HIGH_HALF)) && {_UNPACK_MODE_OK}"),
    VirPackRule("UNPACK_NORM", 8, {0: 0x17, 1: 0x04, 2: 0x54, 6: 0x00, 7: 0x8A}, _UNPACK_FIELDS,
                enc="AGX_APPLE9_ENC_UNPACK_NORM_F16", dest_comps=1,
                guard=f"!(I->immediate & ~(0xffu | AGX_APPLE9_UNPACK_HIGH_HALF | AGX_APPLE9_UNPACK_F16)) && "
                      f"(I->immediate & AGX_APPLE9_UNPACK_F16) && {_UNPACK_MODE_OK}"),
    VirPackRule("CUBE", 12, {0: 0x17, 1: 0x01, 2: 0x54, 4: 0x03, 8: 0x50, 9: 0x21, 10: 0x92},
                (_fb(24, 7, "dst"), _fb(41, 7, "s0"), _fb(48, 1, "live0"),
                 _fb(50, 7, "s1"), _fb(57, 1, "live1"), _fb(59, 7, "s2"), _fb(66, 1, "live2"),
                 _fb(73, 1, "!live0"), _fb(74, 1, "!live1"), _fb(75, 1, "!live2"), _fb(90, 2, "I->immediate")),
                imm_max=2, dest_max=128, src_max=128,
                guard="I->dest_components == (I->immediate == 0 ? 2u : 1u)"),
    VirPackRule("EXTR", 12, {0: 0x27, 1: 0x01, 2: 0x54, 4: 0x02, 8: 0xF0, 9: 0x10, 10: 0x09},
                (_fb(BF_DST_LIN, "dst"), _fb(42, 7, "s0"), _fb(49, 1, "live0"), _fb(72, 1, "!live0"),
                 _fb(50, 5, "I->alu_src_value[2]"), _fb(60, 7, "s1"), _fb(67, 1, "live1"), _fb(74, 1, "!live1")),
                nr_srcs=2, imm_max=0,
                guard="!I->alu_src_uniform_mask && I->alu_src_immediate_mask == BITFIELD_BIT(2) && I->alu_src_value[2] <= 31"),
    VirPackRule("EXTR", 12, {0: 0x27, 1: 0x01, 2: 0x54, 4: 0x02, 8: 0xF0, 9: 0x10, 10: 0x0D},
                (_fb(BF_DST_LIN, "dst"), _fb(42, 7, "s0"), _fb(49, 1, "live0"), _fb(72, 1, "!live0"),
                 _fb(51, 7, "s2"), _fb(58, 1, "live2"), _fb(73, 1, "!live2"),
                 _fb(60, 7, "s1"), _fb(67, 1, "live1"), _fb(74, 1, "!live1")),
                nr_srcs=3, imm_max=0,
                guard="!I->alu_src_uniform_mask && !I->alu_src_immediate_mask"),
    VirPackRule("IMAGE_STORE", 16, {**_IMG_FIXED, 15: 0x01},
                _IMG_BASE_FIELDS + (_fb(57, 8, "I->texture_index"),),
                enc="*", nr_srcs=8, src_max=(249,) + (256,) * 7, src_contig=((0, 8),),
                src_align=((0, 7),),
                guard=f"I->texture_uniform_bindless && !(I->texture_index & 1) && "
                      f"agx_apple9_image_store_pub_count(I) == 8u && {_IMG_COMMON_GUARD}"),
    VirPackRule("IMAGE_STORE", 16, {**_IMG_FIXED, 15: 0x01},
                _IMG_BASE_FIELDS + (_fb(57, 8, "I->texture_index"),),
                enc="*", nr_srcs=4, src_max=(253,) + (256,) * 3, src_contig=((0, 4),),
                src_align=((0, 3),),
                guard=f"I->texture_uniform_bindless && !(I->texture_index & 1) && "
                      f"agx_apple9_image_store_pub_count(I) == 4u && {_IMG_COMMON_GUARD}"),
    VirPackRule("IMAGE_STORE", 16, {**_IMG_FIXED, 14: 0x89},
                _IMG_BASE_FIELDS + (_fb(57, 7, "s8"), _fb(64, 1, "!(I->live_after_mask & (3u << 8))")),
                enc="*", nr_srcs=10, src_max=(249,) + (256,) * 7 + ("AGX_APPLE9_GPR_COUNT - 1", "AGX_APPLE9_GPR_COUNT"),
                src_contig=((0, 8), (8, 2)), src_align=((0, 7),),
                guard=f"!I->texture_uniform_bindless && agx_apple9_image_store_pub_count(I) == 8u && {_IMG_COMMON_GUARD}"),
    VirPackRule("IMAGE_STORE", 16, {**_IMG_FIXED, 14: 0x89},
                _IMG_BASE_FIELDS + (_fb(57, 7, "s4"), _fb(64, 1, "!(I->live_after_mask & (3u << 4))")),
                enc="*", nr_srcs=6, src_max=(253,) + (256,) * 3 + ("AGX_APPLE9_GPR_COUNT - 1", "AGX_APPLE9_GPR_COUNT"),
                src_contig=((0, 4), (4, 2)), src_align=((0, 3),),
                guard=f"!I->texture_uniform_bindless && agx_apple9_image_store_pub_count(I) == 4u && {_IMG_COMMON_GUARD}"),
    VirPackRule("BLOCK_IMAGE_STORE", 12,
                {0: 0x57, 1: 0x10, 2: 0x54, 7: 0x80, 10: 0x01},
                (_fb(25, 8, "s0"), _fb(44, 8, "I->texture_index"), _fb(64, 12, _BLK_MODE), _fb(76, 4, "I->immediate")),
                enc="AGX_APPLE9_ENC_BLOCK_IMAGE_STORE", nr_srcs=3,
                src_max=(253, "AGX_APPLE9_PUBLICATION_COUNT", "AGX_APPLE9_PUBLICATION_COUNT"), src_contig=((0, 3),),
                src_align=((0, 3),), imm_max=15,
                guard="I->texture_dimension == 0 && !I->texture_multisampled"),
    VirPackRule("BLOCK_IMAGE_STORE", 12,
                {0: 0x57, 1: 0x10, 2: 0x54, 7: 0x80, 10: 0x01},
                (_fb(25, 8, "s0"), _fb(44, 8, "I->texture_index"), _fb(64, 12, _BLK_MODE), _fb(76, 4, "I->immediate")),
                enc="AGX_APPLE9_ENC_BLOCK_IMAGE_STORE_EXTENDED", nr_srcs=4,
                src_max=(253, "AGX_APPLE9_PUBLICATION_COUNT", "AGX_APPLE9_PUBLICATION_COUNT", "AGX_APPLE9_PUBLICATION_COUNT"),
                src_contig=((0, 4),), src_align=((0, 3),), imm_max=15,
                guard="(I->texture_dimension == 0 || I->texture_dimension == 2) && "
                      "(I->texture_dimension == 2 || I->texture_multisampled) && "
                      "!(I->texture_multisampled && I->block_store_sample_zero)"),
    VirPackRule("SHARED_ATOMIC", 12, {0: 0x67, 1: 0x03, 2: 0x54, 8: 0x10, 11: 0x48},
                (_fb(24, 7, "dst"), _fb(31, 9, "I->immediate * 4u"), _fb(40, 8, "s0"),
                 _fb(48, 8, "s1"), _fb(65, 3, "I->producer_scoreboard_slot"), _fb(86, 5, "I->atomic_op")),
                nr_srcs=2, dest_comps=1, imm_max=63, prod_slot=True,
                guard="I->memory_components == 1 && agx_apple9_atomic_op_valid(I->atomic_op) && "
                      "I->atomic_op != AGX_APPLE9_ATOMIC_CMPXCHG && I->atomic_op != AGX_APPLE9_ATOMIC_FADD"),
    VirPackRule("SHARED_ATOMIC", 12, {0: 0x67, 1: 0x03, 2: 0x54, 8: 0x10, 11: 0x48},
                (_fb(24, 7, "dst"), _fb(31, 9, "I->immediate * 4u"), _fb(40, 8, "s0"),
                 _fb(48, 8, "s2"), _fb(65, 3, "I->producer_scoreboard_slot"), _fb(86, 5, "I->atomic_op")),
                nr_srcs=3, dest_comps=1, imm_max=63, prod_slot=True,
                src_max=("AGX_APPLE9_GPR_COUNT - 1", "AGX_APPLE9_GPR_COUNT", "AGX_APPLE9_GPR_COUNT"),
                src_contig=((0, 2),),
                guard="I->memory_components == 2 && I->atomic_op == AGX_APPLE9_ATOMIC_CMPXCHG"),
    VirPackRule("PACK_NORM_PART", 10, {0: 0x97, 1: 0x04, 2: 0x54, 4: 0x02, 8: 0x44},
                (_fb(24, 1, "(I->immediate >> 8) & 1u"), _fb(BF_DST_LIN, "dst"),
                 _fb(41, 1, "!!(I->src_hi_mask & 1u)"), _fb(42, 7, "s0"),
                 _fb(50, 1, "!!(I->src_hi_mask & 2u)"), _fb(51, 7, "s1"),
                 _fb(59, 2, "(I->src_half_mask & 1u) ? 1u : 2u"),
                 _fb(61, 2, "(I->src_half_mask & 2u) ? 1u : 2u"),
                 _fb(72, 8, "I->immediate & 0xffu")),
                guard="agx_apple9_vir_dest_components(I) == 1 && "
                      "!(I->src_hi_mask & ~I->src_half_mask) && !(I->immediate & ~0x1ffu) && "
                      "((I->immediate & 0xffu) == 0x82u || (I->immediate & 0xffu) == 0x42u || "
                      "(I->immediate & 0xffu) == 0xc2u || (I->immediate & 0xffu) == 0x62u || "
                      "(I->immediate & 0xffu) == 0x22u || (I->immediate & 0xffu) == 0xa2u)"),
    VirPackRule("PACK_UNORM_2X16", 10, {0: 0x97, 1: 0x04, 2: 0x54, 4: 0x02, 8: 0x44, 9: 0x82},
                (_fb(BF_DST_LIN, "dst"),
                 _fb(41, 1, "!!(I->src_hi_mask & 1u)"), _fb(42, 7, "s0"),
                 _fb(50, 1, "!!(I->src_hi_mask & 2u)"), _fb(51, 7, "s1"),
                 _fb(59, 2, "(I->src_half_mask & 1u) ? 1u : 2u"),
                 _fb(61, 2, "(I->src_half_mask & 2u) ? 1u : 2u")),
                imm_max=0,
                guard="agx_apple9_vir_dest_components(I) == 1 && !(I->src_hi_mask & ~I->src_half_mask)"),
    VirPackRule("PACK_SNORM_2X16", 10, {0: 0x97, 1: 0x04, 2: 0x54, 4: 0x02, 8: 0x44, 9: 0x42},
                (_fb(BF_DST_LIN, "dst"),
                 _fb(41, 1, "!!(I->src_hi_mask & 1u)"), _fb(42, 7, "s0"),
                 _fb(50, 1, "!!(I->src_hi_mask & 2u)"), _fb(51, 7, "s1"),
                 _fb(59, 2, "(I->src_half_mask & 1u) ? 1u : 2u"),
                 _fb(61, 2, "(I->src_half_mask & 2u) ? 1u : 2u")),
                imm_max=0,
                guard="agx_apple9_vir_dest_components(I) == 1 && !(I->src_hi_mask & ~I->src_half_mask)"),
    VirPackRule("PACK_FORMAT", 14,
                {0: 0xA7, 1: 0x06, 2: 0x54, 4: 0x02, 8: 0x10, 9: 0xA0, 10: 0x0A, 11: 0x88, 12: 0x24, 13: 0x08},
                (_fb(BF_DST_LIN, "dst"),
                 _fb(42, 7, "s0"), _fb(49, 1, "live0"), _fb(86, 1, "!live0"),
                 _fb(51, 7, "s1"), _fb(58, 1, "live1"), _fb(87, 1, "!live1"),
                 _fb(60, 7, "s2"), _fb(67, 1, "live2"), _fb(88, 1, "!live2")),
                enc="AGX_APPLE9_ENC_PACK_FORMAT_RGB", nr_srcs=3, imm_max=0,
                guard="!I->alu_src_uniform_mask && !I->alu_src_immediate_mask"),
    VirPackRule("PACK_FORMAT", 14,
                {0: 0xA7, 1: 0x06, 2: 0x54, 4: 0x02, 9: 0xA0, 10: 0x2A, 11: 0x88, 12: 0x24, 13: 0x11},
                (_fb(BF_DST_LIN, "dst"),
                 _fb(42, 7, "s0"), _fb(49, 1, "live0"), _fb(86, 1, "!live0"),
                 _fb(51, 7, "s1"), _fb(58, 1, "live1"), _fb(87, 1, "!live1"),
                 _fb(60, 7, "s2"), _fb(67, 1, "live2"), _fb(88, 1, "!live2"),
                 _fb(69, 7, "s3"), _fb(76, 1, "live3"), _fb(89, 1, "!live3")),
                enc="AGX_APPLE9_ENC_PACK_FORMAT", nr_srcs=4,
                guard="I->immediate == AGX_APPLE9_PACK_R10G10B10A2_UNORM && "
                      "!I->alu_src_uniform_mask && !I->alu_src_immediate_mask"),
    VirPackRule("UNPACK_HALF", 6, {0: 0x09, 2: 0x14, 3: 0x81, 5: 0x02},
                (_fb(BF_DST_SCAT44, "dst"), _fb(_sbf("src", (9, 6), (40, 1)), "s0"),
                 _fb(15, 1, "live0"), _fb(19, 1, "!live0"), _fb(35, 1, "I->immediate")),
                imm_max=1),
    VirPackRule("IMM", 2, {0: 0x0C}, (_fb(4, 4, "dst"), _fb(8, 7, "I->immediate")),
                enc="AGX_APPLE9_ENC_MOV_IMM32", dest_max=16, imm_max=0x7f),
    VirPackRule("IMM", 4, {0: 0x0B}, (_fb(BF_DST_SCAT_LO, "dst"),),
                enc="AGX_APPLE9_ENC_MOV_IMM32", dest_max=64, imm_max=0),
    VirPackRule("IMM", 8, {0: 0x0C, 1: 0x80, 2: 0x02},
                (_fb(_sbf("dst", (4, 4), (22, 2), (19, 1)), "dst"),
                 _fb(_sbf("val", (8, 7), (33, 4), (42, 2), (48, 8), (56, 4), (25, 7)), "I->immediate")),
                enc="AGX_APPLE9_ENC_MOV_IMM32"),
    VirPackRule("GET_SR", 4, {0: 0x0C, 2: 0x10, 3: 0x06},
                (_fb(BF_DST_SCAT_LO, "dst"), _fb(8, 8, "I->immediate & 0xffu")),
                enc="*", dest_max=64,
                guard="I->get_sr_kind == AGX_APPLE9_GET_SR_FIXED_SLOT1 && "
                      "(I->immediate == 0x10c2u || I->immediate == 0x10ddu || I->immediate == 0x10d8u) && "
                      "I->producer_scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_1"),
    VirPackRule("GET_SR", 8, {0: 0x0C, 2: 0x11, 3: 0x06},
                (_fb(BF_DST_SCAT60, "dst"), _fb(8, 8, "I->immediate & 0xffu")),
                enc="*",
                guard="I->get_sr_kind == AGX_APPLE9_GET_SR_FIXED_SLOT1 && "
                      "(I->immediate == 0x10c2u || I->immediate == 0x10ddu || I->immediate == 0x10d8u) && "
                      "I->producer_scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_1"),
    VirPackRule("GET_SR", 4, {0: 0x04, 2: 0x10, 3: 0x06},
                (_fb(BF_DST_SCAT_LO, "dst"), _fb(8, 8, "I->immediate & 0xffu")),
                enc="AGX_APPLE9_ENC_GET_SR16", dest_max=64,
                guard="I->get_sr_kind == AGX_APPLE9_GET_SR_16 && "
                      "I->producer_scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE"),
    VirPackRule("GET_SR", 8, {0: 0x04, 2: 0x11, 3: 0x06},
                (_fb(BF_DST_SCAT60, "dst"), _fb(8, 8, "I->immediate & 0xffu")),
                enc="AGX_APPLE9_ENC_GET_SR16",
                guard="I->get_sr_kind == AGX_APPLE9_GET_SR_16 && "
                      "I->producer_scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE"),
    VirPackRule("GET_SR", 4, {0: 0x0C, 3: 0x06},
                (_fb(BF_DST_SCAT_LO, "dst"), _fb(8, 8, "I->immediate & 0xffu"),
                 _fb(16, 6, "(I->immediate >> 8) & 0x3fu"),
                 _fb(BF_SLOT0_29, "I->producer_scoreboard_slot ? I->producer_scoreboard_slot - 1u : 0u")),
                enc="AGX_APPLE9_ENC_GET_SR", dest_max=64,
                guard="(I->get_sr_kind == AGX_APPLE9_GET_SR_SYNC || "
                      "I->get_sr_kind == AGX_APPLE9_GET_SR_ASYNC) && "
                      "!((I->immediate >> 8) & 0xc0u) && "
                      "I->producer_scoreboard_slot <= AGX_APPLE9_SCOREBOARD_SLOT_6"),
    VirPackRule("GET_SR", 8, {0: 0x0C, 2: 0x01, 3: 0x06},
                (_fb(BF_DST_SCAT60, "dst"), _fb(8, 8, "I->immediate & 0xffu"),
                 _fb(17, 5, "(I->immediate >> 9) & 0x1fu"),
                 _fb(BF_SLOT0_29, "I->producer_scoreboard_slot ? I->producer_scoreboard_slot - 1u : 0u")),
                enc="AGX_APPLE9_ENC_GET_SR_EXTENDED",
                guard="(I->get_sr_kind == AGX_APPLE9_GET_SR_SYNC || "
                      "I->get_sr_kind == AGX_APPLE9_GET_SR_ASYNC) && "
                      "!((I->immediate >> 8) & 0xc1u) && "
                      "I->producer_scoreboard_slot <= AGX_APPLE9_SCOREBOARD_SLOT_6"),
    VirPackRule("IOR_UNIFORM", 4, {0: 0x0B, 2: 0x01, 3: 0x08},
                (_fb(BF_DST_SCAT_LO, "dst"),
                 _fb(_sbf("uni", (9, 6), (19, 1), (28, 1)), "I->immediate")),
                enc="AGX_APPLE9_ENC_UNIFORM_MOVE", nr_srcs=0, dest_max=64,
                imm_max="AGX_APPLE9_UNIFORM_COUNT - 1",
                dep_layout="AGX_APPLE9_DEPENDENCY_INDEX_29_31"),
    VirPackRule("IOR_UNIFORM", 10, {0: 0x0B, 1: 0x01, 2: 0x07, 4: 0x82},
                (_fb(BF_DST_SCAT44, "dst"),
                 _fb(_sbf("uni", (9, 6), (19, 1), (40, 1)), "I->immediate")),
                enc="AGX_APPLE9_ENC_UNIFORM_MOVE", nr_srcs=0,
                imm_max="AGX_APPLE9_UNIFORM_COUNT - 1",
                dep_layout="AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63"),
    VirPackRule("IOR_UNIFORM", 10, {0: 0x0B, 1: 0x01, 2: 0x27, 3: 0x01, 4: 0x82, 5: 0x08},
                (_fb(BF_DST_SCAT44, "dst"),
                 _fb(_sbf("uni", (9, 6), (19, 1), (40, 1)), "I->immediate"),
                 _fb(_sbf("src", (25, 6), (42, 1)), "s0"),
                 _fb(31, 1, "live0"), _fb(20, 1, "!live0")),
                enc="AGX_APPLE9_ENC_LOGIC_UNIFORM", nr_srcs=1,
                imm_max="AGX_APPLE9_UNIFORM_COUNT - 1",
                dep_layout="AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63"),
    VirPackRule("FSAT", 8, {2: 0x14, 3: 0x80, 4: 0x01, 5: 0x02, 7: 0x02},
                (_fb(BF_DST_SCAT44, "dst"), _fb(_sbf("src", (9, 6), (40, 1)), "s0"),
                 _fb(15, 1, "live0"), _fb(19, 1, "!live0")),
                enc="AGX_APPLE9_ENC_HALF_SAT", imm_max=0,
                guard="I->half_op && !I->alu_src_uniform_mask && !I->alu_src_immediate_mask && "
                      "!I->src_abs_mask && !I->src_neg_mask"),
    VirPackRule("FSAT", 8, {0: 0x09, 1: 0x81, 2: 0x24, 3: 0x01, 4: 0x81, 7: 0x02},
                (_fb(BF_DST_SCAT44, "dst"), _fb(_sbf("src", (25, 6), (42, 1)), "s0"),
                 _fb(43, 1, "I->src_neg_mask & 1u"), _fb(31, 1, "live0"), _fb(20, 1, "!live0")),
                enc="AGX_APPLE9_ENC_FLOAT2_IMMEDIATE_EXTENDED",
                guard="!I->half_op && !I->src_abs_mask && !(I->src_neg_mask & ~1u)"),
    VirPackRule("OBJECT_CALL", 10, {0: 0x8F, 1: 0x10, 2: 0x54},
                (_fb(24, 32, "I->immediate"),
                 _fb(56, 16, "((int32_t)I->immediate < 0) ? 0xffffu : 0u")),
                check_no_dest=True, guard="!(I->immediate & 1u)"),
    VirPackRule("JMP_EXEC_ANY", 10, {0: 0x0F, 1: 0x00, 2: 0x54},
                (_fb(24, 32, "I->immediate"),
                 _fb(56, 16, "((int32_t)I->immediate < 0) ? 0xffffu : 0u")),
                guard="!(I->immediate & 1u)"),
    VirPackRule("JMP_EXEC_NONE", 10, {0: 0x0F, 1: 0x01, 2: 0x54},
                (_fb(24, 32, "I->immediate"),
                 _fb(56, 16, "((int32_t)I->immediate < 0) ? 0xffffu : 0u")),
                guard="!(I->immediate & 1u)"),
    VirPackRule("MESH_CONTROL", 6, {0: 0x57, 1: 0x03, 2: 0x54, 5: 0x30},
                (_fb(24, 1, "I->src_hi_mask & 1u"), _fb(25, 7, "s0"),
                 _fb(33, 1, "(I->src_hi_mask >> 1) & 1u"), _fb(34, 7, "s1"),
                 _fb(42, 1, "I->mesh_control42")),
                check_no_dest=True, imm_max=0,
                guard="!I->dest_components && !I->memory_bits && !I->memory_components && "
                      "!I->src_sext_mask && !I->src_abs_mask && !I->src_neg_mask && "
                      "(!I->producer_scoreboard_slot || I->producer_scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_1) && "
                      "I->src_half_mask == 3u && !(I->src_hi_mask & ~3u) && "
                      "!(I->live_after_mask & ~2u) && !I->mesh_release"),
    VirPackRule("MESH_SUBMIT_SCALAR", 6, {0: 0xD7, 1: 0x06, 2: 0x54, 4: 0x06},
                (_fb(24, 7, "s0"), _fb(31, 1, "I->mesh_release")),
                check_no_dest=True, imm_max=0,
                src_max=("AGX_APPLE9_GPR_COUNT - 1", "AGX_APPLE9_GPR_COUNT"),
                src_contig=((0, 2),),
                guard="!I->dest_components && !I->memory_bits && !I->memory_components && "
                      "!I->src_sext_mask && !I->src_abs_mask && !I->src_neg_mask && "
                      "!I->producer_scoreboard_slot && !I->src_half_mask && "
                      "!I->src_hi_mask && !I->mesh_control42 && !I->live_after_mask"),
    VirPackRule("MESH_SUBMIT_CHANNEL", 6, {0: 0xD7, 1: 0x06, 2: 0x54, 4: 0x16},
                (_fb(24, 7, "s0"), _fb(31, 1, "I->mesh_release")),
                check_no_dest=True, imm_max=0,
                src_max=("AGX_APPLE9_GPR_COUNT - 1", "AGX_APPLE9_GPR_COUNT"),
                src_contig=((0, 2),),
                guard="!I->dest_components && !I->memory_bits && !I->memory_components && "
                      "!I->src_sext_mask && !I->src_abs_mask && !I->src_neg_mask && "
                      "!I->producer_scoreboard_slot && !I->src_half_mask && "
                      "!I->src_hi_mask && !I->mesh_control42 && !I->live_after_mask"),
    VirPackRule("PRIVATE_LOAD", 12, {0: 0x6F, 2: 0x54, 5: 0x02, 10: 0x02},
                (_fb(25, 7, "dst"), _fb(33, 7, "s0"),
                 _fb(48, 6, "apple9_private_fmt(I)->fmt"), _fb(54, 3, "slot0"),
                 _fb(64, 13, "I->immediate"),
                 _fb(_sbf("sh", (79, 1), (80, 1)), "apple9_private_fmt(I)->shift")),
                nr_srcs=1, prod_slot=True,
                guard="apple9_local_mem_valid(I, phys, true, true)"),
    VirPackRule("PRIVATE_STORE", 10, {0: 0xEF, 2: 0x54, 5: 0x02, 9: 0x40},
                (_fb(25, 7, "phys[I->src[0]]"), _fb(33, 7, "phys[I->src[I->nr_srcs - 1]]"),
                 _fb(43, 1, "!(I->live_after_mask & BITFIELD_BIT(I->nr_srcs - 1))"),
                 _fb(48, 8, "apple9_private_fmt(I)->fmt"),
                 _fb(56, 2, "((!I->memory_bits || I->memory_bits == 32) && I->nr_srcs == 2u && "
                            "!(I->live_after_mask & 1u)) ? 3u : 0u"),
                 _fb(62, 13, "I->immediate"), _fb(76, 2, "apple9_private_fmt(I)->shift")),
                nr_srcs="*", check_no_dest=True,
                guard="apple9_local_mem_valid(I, phys, true, false)"),
    VirPackRule("SHARED_LOAD", 14, {0: 0x67, 1: 0x02, 2: 0x54, 9: 0x08},
                (_fb(25, 7, "dst"), _fb(34, 6, "I->immediate"), _fb(42, 7, "s0"),
                 _fb(55, 1, "!live0"), _fb(64, 8, "apple9_shared_fmt(I)->width_tag"),
                 _fb(72, 3, "slot0"), _fb(77, 13, "(uint32_t)I->memory_offset"),
                 _fb(94, 2, "apple9_shared_fmt(I)->load_lo >> 6"),
                 _fb(96, 8, "apple9_shared_fmt(I)->load_hi")),
                nr_srcs=1, prod_slot=True,
                guard="apple9_local_mem_valid(I, phys, false, true)"),
    VirPackRule("LOCAL_STORE", 14, {0: 0xE7, 1: 0x02, 2: 0x54, 9: 0x02},
                (_fb(25, 7, "s0"), _fb(34, 6, "I->immediate"),
                 _fb(64, 8, "I->memory_bits == 8 ? 0x84u : I->memory_bits == 16 ? 0x04u : 0x44u"),
                 _fb(75, 13, "(uint32_t)I->memory_offset"),
                 _fb(88, 8, "I->memory_bits == 32 ? 0x30u : I->memory_bits == 16 ? 0x20u : 0x10u")),
                enc="AGX_APPLE9_ENC_LOCAL_STORE", nr_srcs=1, check_no_dest=True, imm_max=63,
                guard="I->local_index_kind == AGX_APPLE9_LOCAL_INDEX_NONE && "
                      "I->dest_components == 0 && "
                      "(I->memory_bits == 8 || I->memory_bits == 16 || I->memory_bits == 32) && "
                      "I->memory_offset >= 0 && I->memory_offset < 8192"),
    VirPackRule("LOCAL_STORE", 14, {0: 0xE7, 1: 0x02, 2: 0x54, 9: 0x02, 12: 0x02},
                (_fb(25, 7, "s0"), _fb(34, 6, "I->immediate"), _fb(42, 7, "s1"),
                 _fb(55, 1, "!live1"),
                 _fb(64, 8, "I->memory_bits == 8 ? 0x84u : I->memory_bits == 16 ? 0x04u : 0x44u"),
                 _fb(75, 13, "(uint32_t)I->memory_offset"),
                 _fb(88, 8, "I->memory_bits == 32 ? 0x30u : I->memory_bits == 16 ? 0x20u : 0x10u")),
                enc="AGX_APPLE9_ENC_LOCAL_STORE_INDEXED", nr_srcs=2, check_no_dest=True, imm_max=63,
                guard="I->local_index_kind == AGX_APPLE9_LOCAL_INDEX_GPR && "
                      "I->dest_components == 0 && "
                      "(I->memory_bits == 8 || I->memory_bits == 16 || I->memory_bits == 32) && "
                      "I->memory_offset >= 0 && I->memory_offset < 8192"),
    VirPackRule("SHARED_STORE", 14, {0: 0xE7, 1: 0x02, 2: 0x54, 9: 0x02, 12: 0x02},
                (_fb(25, 7, "phys[I->src[0]]"), _fb(34, 6, "I->immediate"),
                 _fb(42, 7, "phys[I->src[I->nr_srcs - 1]]"),
                 _fb(55, 1, "!(I->live_after_mask & BITFIELD_BIT(I->nr_srcs - 1))"),
                 _fb(64, 8, "apple9_shared_fmt(I)->width_tag"),
                 _fb(75, 13, "(uint32_t)I->memory_offset"),
                 _fb(88, 8, "apple9_shared_fmt(I)->store_lo")),
                enc="AGX_APPLE9_ENC_SHARED_STORE", nr_srcs="*", check_no_dest=True,
                guard="apple9_local_mem_valid(I, phys, false, false)"),
    VirPackRule("MMA", 12, {0: 0xCF, 1: 0x02, 2: 0x54, 9: 0x40, 10: 0x24},
                (_fb(24, 7, "dst"),
                 _fb(_sbf("src_a", (41, 6), (40, 1)), "apple9_mma_src_reg(I, phys, 0)"),
                 _fb(49, 7, "apple9_mma_src_reg(I, phys, 1)"),
                 _fb(56, 8, "apple9_mma_c_enc(I, phys)"),
                 _fb(65, 2, "agx_apple9_mma_src_type(I->immediate, 0)"),
                 _fb(67, 2, "agx_apple9_mma_src_type(I->immediate, 1)"),
                 _fb(69, 2, "agx_apple9_mma_has_c(I->immediate) ? agx_apple9_mma_src_type(I->immediate, 2) : AGX_APPLE9_MMA_F32"),
                 _fb(88, 1, "agx_apple9_mma_has_c(I->immediate)")),
                enc="AGX_APPLE9_ENC_MMA_F32", nr_srcs="*", has_dest=True, dest_max=256,
                guard="apple9_mma_valid(I, phys, AGX_APPLE9_MMA_F32)"),
    VirPackRule("MMA", 12, {0: 0xCF, 2: 0x54, 4: 0x02, 8: 0x10, 9: 0x42},
                (_fb(BF_DST_LIN, "dst"),
                 _fb(41, 7, "apple9_mma_src_reg(I, phys, 0)"),
                 _fb(49, 7, "apple9_mma_src_reg(I, phys, 1)"),
                 _fb(57, 7, "apple9_mma_src_reg(I, phys, 2)"),
                 _fb(83, 1, "agx_apple9_mma_has_c(I->immediate)")),
                enc="AGX_APPLE9_ENC_MMA_F16", nr_srcs="*", has_dest=True, dest_max=256,
                guard="apple9_mma_valid(I, phys, AGX_APPLE9_MMA_F16)"),
    VirPackRule("HALF_CONV", 6, {0: 0x01, 1: 0x01, 2: 0x1C, 3: 0x81, 5: 0x02},
                (_fb(3, 1, "!!(I->immediate & AGX_APPLE9_HALF_CONV_WIDEN)"),
                 _fb(_bf("widen_w", 8, 1, overlay=True), "!(I->immediate & AGX_APPLE9_HALF_CONV_WIDEN)"),
                 _fb(BF_DST_SCAT44, "dst"), _fb(_sbf("src", (9, 6), (40, 1)), "s0"),
                 _fb(15, 1, "live0"), _fb(_bf("disc", 19, 1, overlay=True), "!live0"),
                 _fb(34, 1, "!!(I->immediate & AGX_APPLE9_HALF_CONV_DST_HI)"),
                 _fb(35, 1, "!!(I->immediate & AGX_APPLE9_HALF_CONV_SRC_HI)")),
                enc="AGX_APPLE9_ENC_HALF_CONV",
                dep_layout="AGX_APPLE9_DEPENDENCY_INDEX_45_47",
                guard="!(I->immediate & ~(AGX_APPLE9_HALF_CONV_WIDEN | "
                      "AGX_APPLE9_HALF_CONV_DST_HI | AGX_APPLE9_HALF_CONV_SRC_HI))"),
    VirPackRule("HALF_CONV", 8, {0: 0x01, 1: 0x01, 2: 0x1C, 3: 0x81, 4: 0x01, 5: 0x02, 6: 0x40},
                (_fb(BF_DST_SCAT44, "dst"), _fb(_sbf("src", (9, 6), (40, 1)), "s0"),
                 _fb(15, 1, "live0"), _fb(_bf("disc", 19, 1, overlay=True), "!live0"),
                 _fb(34, 1, "!!(I->immediate & AGX_APPLE9_HALF_CONV_DST_HI)")),
                enc="AGX_APPLE9_ENC_BFLOAT_CONV",
                dep_layout="AGX_APPLE9_DEPENDENCY_MASK_45_47_61_63",
                guard="(I->immediate & AGX_APPLE9_HALF_CONV_BFLOAT) && "
                      "!(I->immediate & ~(AGX_APPLE9_HALF_CONV_BFLOAT | AGX_APPLE9_HALF_CONV_DST_HI))"),
    VirPackRule("ZERO_HI16", 4, {0: 0x03, 3: 0x01}, (_fb(BF_DST_SCAT_LO, "dst"),),
                dest_max=64, imm_max=0),
    VirPackRule("ZERO_HI16", 8, {0: 0x04, 1: 0x80, 2: 0x06},
                (_fb(_sbf("dst", (4, 4), (22, 2), (19, 1)), "dst"),),
                imm_max=0),
    VirPackRule("PUB_MOV", 4, {0: 0x0B, 2: 0x21, 3: 0x04},
                (_fb(BF_DST_SCAT_LO, "dst"), _fb(_sbf("src", (9, 6), (28, 1)), "s0"),
                 _fb(15, 1, "live0"), _fb(19, 1, "!live0")),
                dest_max=64,
                guard="!(I->immediate & ~(AGX_APPLE9_PUB_MOV_MODE_MASK | AGX_APPLE9_PUB_MOV_SLOT1_HAZARD)) && "
                      "(I->immediate & AGX_APPLE9_PUB_MOV_MODE_MASK) == AGX_APPLE9_PUB_MOV_NORMAL && "
                      "agx_apple9_vir_dest_components(I) == 1 && "
                      "I->producer_scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE"),
    VirPackRule("PUB_MOV", 10, {0: 0x0B, 1: 0x01, 2: 0x27, 4: 0x42},
                (_fb(_sbf("dst", (4, 4), (22, 2), (44, 1), (50, 1)), "dst"),
                 _fb(_sbf("src", (9, 6), (40, 1)), "s0"),
                 _fb(15, 1, "live0"), _fb(19, 1, "!live0"),
                 _fb(68, 1, "(I->immediate & AGX_APPLE9_PUB_MOV_MODE_MASK) == AGX_APPLE9_PUB_MOV_PAIR_LANE_MAJOR")),
                dest_max="AGX_APPLE9_PUBLICATION_COUNT",
                guard="!(I->immediate & ~(AGX_APPLE9_PUB_MOV_MODE_MASK | AGX_APPLE9_PUB_MOV_SLOT1_HAZARD)) && "
                      "(I->immediate & AGX_APPLE9_PUB_MOV_MODE_MASK) <= AGX_APPLE9_PUB_MOV_PAIR_SPLIT && "
                      "I->producer_scoreboard_slot == AGX_APPLE9_SCOREBOARD_SLOT_NONE && "
                      "((I->immediate & AGX_APPLE9_PUB_MOV_MODE_MASK) == AGX_APPLE9_PUB_MOV_PAIR_SPLIT "
                      "? (agx_apple9_vir_dest_components(I) == 2 && phys[I->dest] <= AGX_APPLE9_PUBLICATION_COUNT - 2 && !(phys[I->dest] & 1u)) "
                      ": agx_apple9_vir_dest_components(I) == 1)"),
)


def _split_slice_to_bytes(bit: int, width: int) -> list[tuple[int, int, int, int]]:
    out, val_shift, rem, cur = [], 0, width, bit
    while rem > 0:
        b, off = divmod(cur, 8)
        take = min(rem, 8 - off)
        out.append((b, off, take, val_shift))
        cur += take
        val_shift += take
        rem -= take
    return out


def _validate_bit_layout(name: str, length: int, fixed: dict[int, int],
                         fields: tuple[BitField, ...]) -> None:
    if length == 0:
        if fixed or fields:
            raise ValueError(f"{name}: length-0 rule cannot have fixed bytes or fields")
        return
    if not (1 <= length <= 20):
        raise ValueError(f"{name}: invalid length {length}")
    fixed_bits = 0
    for b_idx, b_val in fixed.items():
        if not (0 <= b_idx < length) or not (0 <= b_val <= 0xFF):
            raise ValueError(f"{name}: invalid fixed byte {b_idx}={b_val:#x}")
        fixed_bits |= b_val << (8 * b_idx)
    used_bits = 0
    for fld in fields:
        fmask, total_width = 0, 0
        for bit, width in fld.slices:
            if width <= 0 or bit < 0 or bit + width > length * 8:
                raise ValueError(f"{name}.{fld.name}: slice ({bit}, {width}) out of {length * 8}b range")
            total_width += width
            smask = ((1 << width) - 1) << bit
            if fmask & smask:
                raise ValueError(f"{name}.{fld.name}: self-overlapping slices")
            fmask |= smask
        if total_width > 32:
            raise ValueError(f"{name}.{fld.name}: total width {total_width} exceeds 32-bit operand")
        if not fld.overlay:
            if fmask & fixed_bits:
                raise ValueError(f"{name}.{fld.name}: overlaps fixed bits ({(fmask & fixed_bits):#x})")
            if fmask & used_bits:
                raise ValueError(f"{name}.{fld.name}: overlaps earlier field ({(fmask & used_bits):#x})")
        used_bits |= fmask


def validate_pack_specs(encodings: tuple[Encoding, ...], opcodes: tuple[VirOpcode, ...]) -> None:
    enc_by_enum = {e.enum_name: e for e in encodings}
    op_by_name = {o.name: o for o in opcodes}
    seen_fmts: set[str] = set()
    for pf in PACK_FORMATS + PACK_PATCHES:
        if pf.name in seen_fmts or len({f.name for f in pf.fields}) != len(pf.fields):
            raise ValueError(f"PackFormat {pf.name}: duplicate format or field name")
        seen_fmts.add(pf.name)
        _validate_bit_layout(pf.name, pf.length, pf.fixed, pf.fields)
    for sl in SCATTERED_LAYOUTS:
        if len({len(sl.lo), len(sl.cache), len(sl.disc), len(sl.file), len(sl.hi)}) != 1:
            raise ValueError(f"ScatteredLayout {sl.name}: mismatched slot array lengths")
    for idx, rule in enumerate(VIR_PACK_RULES):
        if rule.op not in op_by_name:
            raise ValueError(f"VirPackRule: unknown opcode {rule.op!r}")
        op_info = op_by_name[rule.op]
        if op_info.fixed_encoding is not None and rule.enc is not None and rule.enc != op_info.fixed_encoding:
            raise ValueError(
                f"VirPackRule {rule.op}: enc {rule.enc!r} conflicts with fixed_encoding {op_info.fixed_encoding!r}"
            )
        enc = rule.enc or op_info.fixed_encoding
        if enc not in ("*", "AGX_APPLE9_ENC_PSEUDO") and (enc is None or enc not in enc_by_enum):
            raise ValueError(f"VirPackRule {rule.op}: missing/unknown encoding {enc!r}")
        _validate_bit_layout(f"{rule.op}#{idx}", rule.length, rule.fixed,
                             tuple(f for f, _ in rule.fields))


def _emit_field_writes(lines: list[str], ind: str, arr: str,
                       fld: BitField, val_expr: str) -> None:
    val_off = 0
    for bit, width in fld.slices:
        for b_idx, off, take, sub_shift in _split_slice_to_bytes(bit, width):
            shift = val_off + sub_shift
            mask = (1 << take) - 1
            v = f"((uint32_t)({val_expr}))"
            expr = f"(({v} >> {shift}) & {mask:#x}u)" if shift else f"({v} & {mask:#x}u)"
            shifted = f"({expr} << {off})" if off else expr
            if fld.overlay:
                clr = (~(mask << off)) & 0xFF
                lines.append(f"{ind}{arr}[{b_idx}] = (uint8_t)(({arr}[{b_idx}] & {clr:#04x}u) | {shifted});")
            else:
                lines.append(f"{ind}{arr}[{b_idx}] |= (uint8_t){shifted};")
        val_off += width


def render_pack_header(opcodes: tuple[VirOpcode, ...]) -> str:
    op_by_name = {o.name: o for o in opcodes}
    lines = [
        "/* Copyright 2026 The Asahi Linux Contributors\n"
        " * SPDX-License-Identifier: MIT\n"
        " * Generated by agx_apple9_isa.py -- DO NOT EDIT. */\n"
        "#ifndef AGX_APPLE9_PACK_H\n"
        "#define AGX_APPLE9_PACK_H\n",
    ]
    for sl in SCATTERED_LAYOUTS:
        arr = lambda xs: "{" + ", ".join(map(str, xs)) + "}"
        lines += [
            f"static inline void a9_{sl.name}_dst(uint8_t *b, unsigned d) {{ pack_scattered_dst(b, d, {sl.dst_hi}); }}",
            f"static inline void a9_{sl.name}_gpr(uint8_t *b, unsigned s, unsigned r, bool live) {{",
            f"   static const uint8_t lo[] = {arr(sl.lo)}, hi[] = {arr(sl.hi)}, c[] = {arr(sl.cache)}, d[] = {arr(sl.disc)};",
            "   set_bits(b, lo[s], 6, r & 0x3fu); set_bits(b, hi[s], 1, (r >> 6) & 1u);",
            "   if (live) { set_bits(b, c[s], 1, 1); set_bits(b, d[s], 1, 0); }",
            "}",
            f"static inline void a9_{sl.name}_uniform(uint8_t *b, unsigned s, unsigned u) {{",
            f"   static const uint8_t lo[] = {arr(sl.lo)}, c[] = {arr(sl.cache)}, d[] = {arr(sl.disc)}, f[] = {arr(sl.file)}, hi[] = {arr(sl.hi)};",
            "   set_bits(b, lo[s], 6, u & 0x3fu); set_bits(b, c[s], 1, 0); set_bits(b, d[s], 1, (u >> 6) & 1u);",
            "   set_bits(b, hi[s], 1, u >> 7); set_bits(b, f[s], 1, 1);",
            "}",
        ]
    lines += [
        "static inline bool a9_scat2_regs(uint8_t *b, unsigned dst, unsigned a, unsigned c,",
        "                                 uint8_t live, unsigned max_dst) {",
        "   if (dst >= max_dst || a >= AGX_APPLE9_GPR_COUNT || c >= AGX_APPLE9_GPR_COUNT) return false;",
        "   a9_scat2_dst(b, dst); a9_scat2_gpr(b, 0, a, live & 1u); a9_scat2_gpr(b, 1, c, live & 2u); return true;",
        "}",
        "static inline void a9_scat2_imm_u8(uint8_t *b, uint32_t v, bool b24) {",
        "   set_bits(b, 20, 1, v >> 7); set_bits(b, 24, 1, b24); set_bits(b, 25, 6, (v >> 1) & 0x3fu);",
        "   set_bits(b, 31, 1, 1); set_bits(b, 36, 1, v & 1u); set_bits(b, 41, 1, 1); set_bits(b, 42, 1, 0);",
        "}",
        "static inline void a9_scat4_imm_byte(uint8_t *b, unsigned s, uint8_t byte_val, uint32_t disc) {",
        "   static const uint8_t bi[] = {1, 3, 5, 9}, d[] = {19, 20, 39, 71}, hi[] = {56, 58, 38, 70}, f[] = {55, 57, 37, 69};",
        "   b[bi[s]] = byte_val; set_bits(b, d[s], 1, disc); set_bits(b, hi[s], 1, 0); set_bits(b, f[s], 1, 1);",
        "}",
    ]

    for pf in PACK_FORMATS:
        fparams = ", ".join(["uint8_t *bytes"] + [f"uint32_t {f.name}" for f in pf.fields])
        init_vals = ", ".join(f"{pf.fixed.get(i, 0):#04x}" for i in range(pf.length))
        lines.append(f"static inline void a9_encode_{pf.name}({fparams}) {{")
        lines.append(f"   uint8_t out[{pf.length}] = {{ {init_vals} }};")
        for fld in pf.fields:
            _emit_field_writes(lines, "   ", "out", fld, fld.name)
        lines.append(f"   memcpy(bytes, out, {pf.length});")
        lines.append("}")
        pparams = ", ".join(["struct agx_apple9_packed_instruction *_p"] + [f"uint32_t {f.name}" for f in pf.fields])
        pargs = ", ".join(["_buf"] + [f.name for f in pf.fields])
        lines.append(f"static inline void a9_pack_{pf.name}({pparams})")
        lines.append(f"{{ uint8_t _buf[{pf.length}]; a9_encode_{pf.name}({pargs}); packed_init(_p, _buf, {pf.length}); }}")
    for pf in PACK_PATCHES:
        fparams = ", ".join(["uint8_t *bytes"] + [f"uint32_t {f.name}" for f in pf.fields])
        lines.append(f"static inline void a9_patch_{pf.name}({fparams}) {{")
        for fld in pf.fields:
            _emit_field_writes(lines, "   ", "bytes", fld, fld.name)
        lines.append("}")

    rules_by_op: dict[str, list[VirPackRule]] = {}
    for rule in VIR_PACK_RULES:
        rules_by_op.setdefault(rule.op, []).append(rule)

    lines += [
        "static bool agx_apple9_pack_generated_vir(const struct agx_apple9_vir_instr *I,",
        "   const uint8_t *phys, struct agx_apple9_packed_instruction *packed,",
        "   enum agx_apple9_dependency_layout *packed_layout, bool *handled) {",
        "   *handled = true;",
        "   switch (I->op) {",
    ]
    for op_name, rules in rules_by_op.items():
        op_info = op_by_name[op_name]
        lines.append(f"   case {op_info.enum_name}: {{")
        for rule in rules:
            nr_srcs = rule.nr_srcs if rule.nr_srcs is not None else op_info.arity
            has_dest = rule.has_dest if rule.has_dest is not None else (P_NO_DEST not in op_info.props)
            conds = []
            if nr_srcs != "*":
                conds.append(f"I->nr_srcs == {nr_srcs}u")
            if has_dest:
                conds.append("I->dest != AGX_APPLE9_VREG_INVALID")
            elif rule.check_no_dest:
                conds.append("I->dest == AGX_APPLE9_VREG_INVALID")
            if rule.dest_comps is not None:
                conds.append(f"I->dest_components == {rule.dest_comps}u")
            if rule.imm_max is not None:
                conds.append("I->immediate == 0" if rule.imm_max == 0 else f"I->immediate <= ({rule.imm_max})")
            if rule.imm_in is not None:
                conds.append("(" + " || ".join(f"I->immediate == {v}u" for v in rule.imm_in) + ")")
            if rule.prod_slot:
                conds += ["I->producer_scoreboard_slot >= AGX_APPLE9_SCOREBOARD_SLOT_1",
                          "I->producer_scoreboard_slot <= AGX_APPLE9_SCOREBOARD_SLOT_6"]
            if rule.guard:
                conds.append(f"({rule.guard})")

            lines.append(f"      if ({' && '.join(conds)}) do {{")
            joined = " ".join(expr for _, expr in rule.fields)
            if has_dest:
                dmax = rule.dest_max if rule.dest_max is not None else "AGX_APPLE9_GPR_COUNT"
                if str(dmax) != "256" or "dst" in joined or rule.dest_contig:
                    lines.append("         const unsigned dst = phys[I->dest];")
                if str(dmax) != "256":
                    lines.append(f"         if (!(dst < ({dmax}))) break;")
                if rule.dest_contig and rule.dest_comps:
                    for c in range(1, rule.dest_comps):
                        lines.append(f"         if (phys[I->dest + {c}] != dst + {c}) break;")
            contig_of = {}
            for start, count in rule.src_contig:
                for c in range(1, count):
                    contig_of[start + c] = (start, c)
            align_of = dict(rule.src_align)
            if isinstance(nr_srcs, int):
                for s in range(nr_srcs):
                    lines.append(f"         if (I->src[{s}] == AGX_APPLE9_VREG_INVALID) break;")
                    lines.append(f"         const unsigned s{s} = phys[I->src[{s}]];")
                    smax = (rule.src_max[s] if isinstance(rule.src_max, tuple)
                            else (rule.src_max if rule.src_max is not None else "AGX_APPLE9_GPR_COUNT"))
                    if str(smax) != "256":
                        lines.append(f"         if (!(s{s} < ({smax}))) break;")
                    if s in align_of:
                        lines.append(f"         if (s{s} & {align_of[s]}u) break;")
                    if s in contig_of:
                        base_s, off_s = contig_of[s]
                        lines.append(f"         if (s{s} != s{base_s} + {off_s}) break;")
                for s in range(nr_srcs):
                    if f"live{s}" in joined:
                        lines.append(f"         const bool live{s} = !!(I->live_after_mask & BITFIELD_BIT({s}));")
            if rule.prod_slot and "slot0" in joined:
                lines.append("         const unsigned slot0 = I->producer_scoreboard_slot - 1u;")

            if rule.dep_layout:
                lines.append(f"         *packed_layout = {rule.dep_layout};")
            if rule.length == 0:
                lines.append("         packed->length = 0;")
            else:
                init_vals = ", ".join(f"{rule.fixed.get(i, 0):#04x}" for i in range(rule.length))
                lines.append(f"         uint8_t out[{rule.length}] = {{ {init_vals} }};")
                for fld, expr in rule.fields:
                    _emit_field_writes(lines, "         ", "out", fld, expr)
                lines.append(f"         packed_init(packed, out, {rule.length});")
            lines.append("         return true;")
            lines.append("      } while (0);")
        lines.append("      return false;\n   }")
    lines.append("   default: *handled = false; return false;\n   }\n}\n#endif\n")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-h", type=Path, help="Output generated machine table header path")
    parser.add_argument("--out-c", type=Path, help="Output generated machine table source path")
    parser.add_argument("--out-vir-h", type=Path, help="Output generated VIR table header path")
    parser.add_argument("--out-vir-c", type=Path, help="Output generated VIR table source path")
    parser.add_argument("--out-pack-h", type=Path, help="Output generated bitfield packer header path")
    parser.add_argument(
        "--check",
        type=Path,
        metavar="MACHINE_H",
        help="Validate schema and check enum sync against agx_apple9_machine.h",
    )
    parser.add_argument(
        "--check-ir",
        type=Path,
        metavar="IR_H",
        help="Validate VIR opcode/sub-enum sync against agx_apple9_ir.h",
    )
    args = parser.parse_args(argv)

    validate_encodings(ENCODINGS)
    validate_vir_tables(ENCODINGS, VIR_OPCODES)
    validate_pack_specs(ENCODINGS, VIR_OPCODES)

    if args.check is not None:
        check_against_header(ENCODINGS, args.check)

    if args.check_ir is not None:
        check_against_ir_header(VIR_OPCODES, args.check_ir)

    if args.out_h is not None:
        args.out_h.parent.mkdir(parents=True, exist_ok=True)
        args.out_h.write_text(render_header(ENCODINGS), encoding="utf-8", newline="\n")

    if args.out_c is not None:
        args.out_c.parent.mkdir(parents=True, exist_ok=True)
        args.out_c.write_text(render_source(ENCODINGS), encoding="utf-8", newline="\n")

    if args.out_vir_h is not None:
        args.out_vir_h.parent.mkdir(parents=True, exist_ok=True)
        args.out_vir_h.write_text(render_vir_header(VIR_OPCODES), encoding="utf-8", newline="\n")

    if args.out_vir_c is not None:
        args.out_vir_c.parent.mkdir(parents=True, exist_ok=True)
        args.out_vir_c.write_text(render_vir_source(VIR_OPCODES), encoding="utf-8", newline="\n")

    if args.out_pack_h is not None:
        args.out_pack_h.parent.mkdir(parents=True, exist_ok=True)
        args.out_pack_h.write_text(render_pack_header(VIR_OPCODES), encoding="utf-8", newline="\n")

    if (args.check is None and args.check_ir is None and
            args.out_h is None and args.out_c is None and
            args.out_vir_h is None and args.out_vir_c is None and
            args.out_pack_h is None):
        parser.error("specify at least one output or check option")

    return 0


if __name__ == "__main__":
    sys.exit(main())
