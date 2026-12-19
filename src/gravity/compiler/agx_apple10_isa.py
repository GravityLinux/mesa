#!/usr/bin/env python3
# Copyright 2026 The Asahi Linux Contributors
# SPDX-License-Identifier: MIT
"""Apple10 (G17G/G17S) instruction forms, decoder and C table generator."""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Field:
    name: str
    bits: tuple[int, ...]
    doc: str = ""

    @property
    def width(self) -> int:
        return len(self.bits)

    def get(self, v: int) -> int:
        return sum(((v >> b) & 1) << i for i, b in enumerate(self.bits))

    def put(self, v: int, x: int) -> int:
        for i, b in enumerate(self.bits):
            v = (v & ~(1 << b)) | (((x >> i) & 1) << b)
        return v


@dataclass(frozen=True)
class Form:
    name: str
    length: int
    base: int
    fields: tuple[Field, ...]
    family: str
    doc: str = ""
    fixed_mask: int = 0

    @property
    def field_mask(self) -> int:
        m = 0
        for f in self.fields:
            for b in f.bits:
                m |= 1 << b
        return m

    def fixed_value(self) -> int:
        return self.base & self.fixed_mask

    def field(self, name: str) -> Field:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(f"{self.name}: no field {name}")

    def encode(self, **values: int) -> bytes:
        v = self.base
        for k, x in values.items():
            f = self.field(k)
            if x >> f.width:
                raise ValueError(f"{self.name}.{k}={x} exceeds {f.width} bits")
            v = f.put(v, x)
        return v.to_bytes(self.length, "little")


def F(name: str, *bits: int, doc: str = "") -> Field:
    return Field(name, tuple(bits), doc)


def R(name: str, lo: int, hi: int, doc: str = "") -> Field:
    return Field(name, tuple(range(lo, hi + 1)), doc)


FORMS: list[Form] = []


def form(name: str, length: int, base: str | int, *fields: Field,
         family: str, doc: str = "") -> Form:
    if isinstance(base, str):
        raw = bytes.fromhex(base.replace(" ", ""))
        if len(raw) != length:
            raise ValueError(f"{name}: base is {len(raw)} bytes, want {length}")
        basev = int.from_bytes(raw, "little")
    else:
        basev = base
    seen: dict[int, str] = {}
    names = set()
    for f in fields:
        if f.name in names or f.name == "init":
            raise ValueError(f"{name}: duplicate or reserved field {f.name}")
        names.add(f.name)
        for b in f.bits:
            if b >= length * 8:
                raise ValueError(f"{name}.{f.name}: bit {b} beyond {length} bytes")
            if b in seen:
                raise ValueError(f"{name}: bit {b} in both {seen[b]} and {f.name}")
            seen[b] = f.name
    all_bits = (1 << (length * 8)) - 1
    fmask = 0
    for b in seen:
        fmask |= 1 << b
    fo = Form(name, length, basev, tuple(fields), family, doc, all_bits & ~fmask)
    if any(x.name == name for x in FORMS):
        raise ValueError(f"duplicate form {name}")
    FORMS.append(fo)
    return fo


# ---------------------------------------------------------------------------
# Shared Apple10 fields.
# ---------------------------------------------------------------------------

DST = F("dst", 4, 59, 60, 7, 61, 23, 19, doc="GPR destination")
WAIT8 = F("wait", 10, 11, 12, 13, 14, 63, 22, 3, doc="scoreboard wait mask, slots 0..7")
WAIT6 = F("wait", 10, 11, 12, 13, 14, 15, doc="scoreboard wait mask, slots 0..5")
WAIT7 = F("wait7", 3, doc="wait on scoreboard slot 7")

A8 = F("a", 70, 71, 72, 73, 74, 75, 76, 77, doc="reg*2+hi or 8-bit literal")
B8 = F("b", 8, 9, 29, 30, 31, 47, 64, 65, doc="reg*2+hi or 8-bit literal")
C8 = F("c", 82, 97, 98, 99, 68, 101, 80, 103, doc="reg*2+hi or 8-bit literal")
B8_MUL64 = F("b", 8, 9, 28, 29, 31, 30, 64, 65)
ASHIFT = F("ashift", 80, 82, 88, doc="0:<<4 1:<<0 2:<<1 3:<<2 4:<<3")

SRC_A7 = (9, 29, 30, 31, 47, 64, 65)
SRC_B7 = (9, 28, 29, 31, 30, 64, 65)


def src8(name: str, regbits: tuple[int, ...], hi: int = 8) -> Field:
    return F(name, hi, *regbits)


# ---------------------------------------------------------------------------
# Integer add / multiply-add / shift family (byte 6 = 0xaN, byte 7 = 0x02).
# ---------------------------------------------------------------------------

_ADD_COMMON = (DST, WAIT8, A8, F("a_wide", 79), F("a_rel", 85),
               F("a_lit", 81, 83, doc="0:GPR 1:uniform 3:imm8"),
               B8, F("b_wide", 67))

IADD = form("iadd", 12, "2f 00 04 1a 21 00 a3 02 08 80 01 00",
            *_ADD_COMMON, F("dst_w32", 25, doc="1:32-bit 0:16-bit zero-extended"),
            F("dst_cache", 35), F("a_cache", 84), F("b_cache", 15),
            F("b_lit", 34, doc="with b_rel: 0,x=GPR 1,0=uniform 1,1=imm8"), F("b_rel", 69),
            F("sx_b", 86), F("sx_a", 87), ASHIFT, F("sat", 68),
            F("dst_uniform", 36),
            family="alu", doc="d = (a << ashift) + b")
form("iadd_export", 12, "2f 00 04 0a 21 00 a3 02 08 80 01 00",
     *_ADD_COMMON, F("dst_w32", 25), F("dst_cache", 35), F("a_cache", 84), F("b_cache", 15),
     F("b_lit", 34), F("b_rel", 69), F("sx_b", 86), F("sx_a", 87), ASHIFT, F("sat", 68),
     F("slot", 40, 41, 42, doc="producer slot for publication export"),
     family="alu", doc="pub = (a << ashift) + b (bit 28 = 0 selects publication export)")
ISUB = form("isub", 12, "2f 00 04 1a 21 00 a2 02 08 80 01 00",
            *_ADD_COMMON, F("b_lit", 21, doc="with b_rel: 0,x=GPR 1,0=uniform 1,1=imm8"),
            F("b_rel", 34),
            F("sat_s", 86), F("sx_a", 87), F("sat_s2", 43), ASHIFT, F("sat", 68),
            family="alu", doc="d = b - (a << ashift)")
IMAD = form("imad", 14, "2f 00 04 1a 21 00 a1 02 08 80 00 00 00 00",
            *_ADD_COMMON, F("b_lit", 34, doc="with b_rel: 0,x=GPR 1,0=uniform 1,1=imm8"),
            F("b_rel", 69),
            C8, F("c_wide", 86), F("c_rel", 87),
            F("c_lit", 96, doc="with c_lit2: 0,0=GPR 1,0=uniform 1,1=imm8"), F("c_lit2", 105),
            F("sx_a", 95), F("sx_b", 94),
            family="alu", doc="d = a * b + c")
IMUL_WIDE = form("imul_wide", 12, "2f 00 04 02 21 00 a9 02 08 81 00 30",
                 DST, WAIT8, A8, F("a_wide", 79), F("a_rel", 85), F("a_lit", 81, 83),
                 B8_MUL64, F("b_wide", 67),
                 F("b_lit", 34, doc="with b_rel=0: uniform source"), F("b_rel", 69),
                 F("sx_a", 43, doc="signed operand a"), F("sx_b", 95, doc="signed operand b"),
                 family="alu", doc="64-bit d = a * b (independent per-operand signedness)")
ISHL = form("ishl", 14, "27 00 00 1a 22 00 a0 02 08 80 00 34 00 00",
            DST, WAIT8, A8, F("a_wide", 79), F("a_rel", 85), F("a_lit", 68, 69),
            B8, F("b_wide", 67), F("b_lit", 21), F("b_rel", 34),
            family="alu", doc="d = b << a")

def ones(length: int, *bits: int, **bytes_: int) -> int:
    v = 0
    for b in bits:
        v |= 1 << b
    for k, x in bytes_.items():
        v |= x << (8 * int(k[1:]))
    return v


USHR = form("ushr", 14, "27 00 00 1a 22 00 a1 02 08 80 00 34 00 00",
            DST, WAIT8, A8, F("a_wide", 79), F("a_rel", 85), F("a_lit", 68, 69),
            B8, F("b_wide", 67), F("b_lit", 21), F("b_rel", 34),
            F("count", 108, 109, 110, 111, 96, doc="bitfield extract width, 0 = 32"),
            family="alu", doc="d = b >> a (logical), optionally width-limited")
ISHR = form("ishr", 12, "2f 00 00 1a 22 00 a3 02 08 80 40 00",
            DST, WAIT8, A8, F("a_wide", 79), F("a_rel", 85), F("a_lit", 68, 69),
            B8, F("b_wide", 67), F("b_lit", 21), F("b_rel", 34),
            family="alu", doc="d = b >> a (arithmetic)")
EXTR = form("extr", 14, "27 00 00 02 22 a0 a2 02 00 80 44 00 00 00",
            DST, WAIT8, F("hi", 9, 27, 28, 29, 30, 31, 80), F("hi_rel", 66),
            F("lo", 97, 98, 99, 100, 101, 102, 103), F("lo_rel", 107),
            A8, F("a_lit", 83, 84), F("a_rel", 85),
            family="alu", doc="d = (hi:lo) >> (a & 31)")

_SPECIAL = {
    # name: (op byte, layout_b, neg, abs, sat)
    "fround": (0xa0, False, 43, 78, 76),
    "frcp": (0xa1, False, 43, 79, 77),
    "fsqrt_factor": (0xa2, False, 43, 78, 76),
    "frsq": (0xa3, False, 43, 78, 76),
    "fsin_factor": (0xa6, False, 43, 78, 76),
    "flog2": (0xa4, True, 70, 79, 76),
    "fexp2": (0xa5, True, 70, 79, 76),
}
for _n, (_op, _lb, _neg, _abs, _sat) in _SPECIAL.items():
    _base = ones(10, b0=0x27, b2=0x04, b3=0x08 if _lb else 0x10, b4=0x22, b5=0x20,
                 b6=_op, b7=0x02)
    _flds = [DST, WAIT8, src8("src", SRC_B7 if _lb else SRC_A7), F("src_w32", 68),
             F("src_w16", 67), F("src_rel", 69), F("neg", _neg), F("abs", _abs),
             F("sat", _sat)]
    _flds += [F("dst_w32", 25), F("dst_w16", 44)] if _lb else [F("dst_w32", 27), F("dst_w16", 25)]
    if _n == "fround":
        _flds.append(F("round", 70, 71, doc="0 even, 1 floor, 2 ceil, 3 trunc"))
    if _n == "frcp":
        _flds += [F("src_cache", 15), F("dst_cache", 35),
                  F("iter_wait", 21, doc="wait on iterator pipeline; deadlocks without iter")]
    form(_n, 10, _base, *_flds, family="alu", doc="transcendental / rounding unit")

form("bit_reverse", 10, "2f 00 00 1a 22 00 a9 02 00 00",
     DST, WAIT8, src8("src", SRC_A7), F("src_w32", 67), F("dst_w32", 25), F("src_rel", 34),
     family="alu")
form("ufind_msb", 10, "2f 80 00 1a 2a 00 ab 02 00 00",
     DST, WAIT8, src8("src", SRC_A7), F("src_w32", 67), F("dst_w32", 25), F("src_rel", 69),
     family="alu")
form("bit_count", 10, "2f 00 00 00 32 30 aa 02 00 00",
     DST, WAIT8, F("src", 8, 9, 46, 47, 25, 27, 28, 29), F("src_w32", 31), F("src_rel", 66),
     F("ctl24", 24),
     family="alu")

LOGIC = form("logic", 10, ones(10, 0, 1, 5, 17, 18, 36, 37, 44, 45, 53, 55, 57),
             DST, WAIT8, F("a", 8, 9, 46, 47, 25, 27, 28, 29), F("a_wide", 31), F("a_rel", 66),
             F("a_uniform", 64, doc="uniform operand a"),
             F("b", 70, 71, 72, 73, 74, 75, 76, 77),
             F("b_lit", 48, 49, doc="0:GPR 1:uniform 3:imm8"), F("b_wide", 79), F("b_rel", 50),
             F("tt", 32, 43, 33, 16, doc="truth table: (0,0) (0,1) (1,0) (1,1)"),
             F("dst_gpr", 36, doc="0 = publication destination"), F("dst_hi", 20),
             F("slot", 40, 41, 42, doc="producer slot for publication writes"),
             family="alu", doc="bitwise logic; also publication moves")

form("i2f", 10, ones(10, 0, 1, 2, 5, 33, 37, 47, 48, 49, 50, 51, 53, 55, 57),
     DST, WAIT8, F("src", 8, 9, 28, 29, 31, 30, 64, 65), F("dst_f32", 25),
     F("dst_cache", 35), F("src_cache", 15),
     F("src_w32", 67), F("signed", 70), F("src_rel", 69), F("ctl24", 24), F("ctl68", 68),
     family="alu", doc="integer to float")
form("i2f_export", 10, "27 00 00 0a 22 00 af 02 00 00",
     DST, WAIT8, F("src", 8, 9, 28, 29, 31, 30, 64, 65), F("dst_f32", 25),
     F("dst_cache", 35), F("src_cache", 15),
     F("src_w32", 67), F("signed", 70), F("src_rel", 69),
     F("slot", 44, 45, 46, doc="producer slot for publication export"),
     family="alu", doc="integer to float publication export (bit 47=0, bit 27=1)")
form("f2i", 10, ones(10, 0, 1, 2, 5, 27, 28, 33, 37, 49, 50, 51, 53, 55, 57, 72),
     DST, WAIT8, F("src", 8, 9, 29, 30, 31, 47, 64, 65), F("dst_w32", 25), F("dst_w8", 35),
     F("src_w16", 67), F("src_w32", 68), F("kind", 70, 71, 73), F("neg", 43), F("src_rel", 69),
     F("ctl24", 24),
     family="alu", doc="float to integer")

_SEL_W = F("wait", 10, 11, 12, 13, 14, 63)
form("select_i", 14, ones(14, 1, 5, 16, 17, 18, 25, 27, 32, 33, 37, 50, 51, 53, 55, 57, 108),
     DST, _SEL_W, F("ca", 70, 71, 72, 73, 74, 75, 76, 77), F("ca_lit", 64, 81), F("ca_wide", 79),
     F("ca_rel", 85), F("cb", 9, 29, 30, 31, 47, 48, 49), F("cb_rel", 34),
     F("s1", 82, 83, 24, 67, 68, 69, 80, 88), F("s1_lit", 86), F("s1_rel", 87),
     F("s0", 65, 101, 98, 104, 96, 97, 99), F("s0_rel", 107),
     F("cond", 22, 90, 109),
     family="alu", doc="d = (ca cond cb) ? s1 : s0, integer compare")
form("select_i_s0lit", 14, ones(14, 1, 5, 16, 17, 18, 25, 27, 32, 33, 37, 50, 51, 53, 55, 57, 108, 91),
     DST, _SEL_W, F("ca", 70, 71, 72, 73, 74, 75, 76, 77), F("ca_lit", 64, 81), F("ca_wide", 79),
     F("ca_rel", 85), F("cb", 9, 29, 30, 31, 47, 48, 49), F("cb_rel", 34),
     F("s1", 82, 83, 24, 67, 68, 69, 80, 88), F("s1_lit", 86), F("s1_rel", 87),
     F("s0", 96, 65, 101, 98, 104, 106, 97, 99),
     F("cond", 22, 90, 109),
     family="alu")
form("select_f", 14, ones(14, 1, 5, 16, 17, 18, 25, 27, 32, 33, 37, 53, 55, 57, 68, 80, 110),
     DST, _SEL_W, F("ca", 71, 72, 73, 74, 75, 76, 77), F("ca_rel", 85),
     F("cb", 9, 29, 30, 31, 47, 64, 48), F("cb_rel", 66),
     F("s1", 82, 97, 65, 99, 100, 69, 102, 103), F("s1_lit", 86), F("s1_rel", 87),
     F("s0", 24, 101, 98, 104, 106, 107, 88), F("s0_rel", 93),
     F("cond", 22, 90, 94), F("ca_abs", 109), F("cb_abs", 108), F("cb_neg", 43),
     family="alu", doc="d = (ca cond cb) ? s1 : s0, float compare")
form("select_f_s0lit", 14, ones(14, 1, 5, 16, 17, 18, 25, 27, 32, 33, 37, 53, 55, 57, 68, 80, 110, 91),
     DST, _SEL_W, F("ca", 71, 72, 73, 74, 75, 76, 77), F("ca_rel", 85),
     F("cb", 9, 29, 30, 31, 47, 64, 48), F("cb_rel", 66),
     F("s1", 82, 97, 65, 99, 100, 69, 102, 103), F("s1_lit", 86), F("s1_rel", 87),
     F("s0", 98, 24, 101, 104, 105, 106, 107, 88),
     F("cond", 22, 90, 94), F("ca_abs", 109), F("cb_abs", 108), F("cb_neg", 43),
     family="alu")

# Unified memory: 4-byte head + 4/6/10-byte part (bit 63 = ext, bit 64 = wide).
_MEM_HEAD = (F("reg", 4, 5, 6, 7, 22, 23), F("w32", 3), F("base", 9, 10, 11, 12, 13, 14, 15),
             F("index", 25, 26, 27, 28, 29, 30, 31))
_MEM_PART8 = (F("coherent", 51), F("shared", 33), F("private", 49), F("gpr_base", 39),
              F("reg_hi", 44), F("has_index", 41), F("index_rel", 42),
              F("comps", 37, 38, 43), F("scale", 61, 62),
              F("offset", 53, 54, 55, 56, 57, 58, 59, 60),
              F("wait", 45, 46, 47, doc="1-based single wait slot code"))
_MEM_PART10 = (F("coherent", 51), F("shared", 33), F("private", 49), F("gpr_base", 39),
               F("reg_hi", 44), F("has_index", 41), F("index_rel", 42), F("byte", 74),
               F("comps", 37, 38, 43, 65), F("scale", 61, 62, 71),
               F("offset", 53, 54, 55, 56, 57, 58, 59, 60),
               F("wait", 45, 46, 47, 77, 78, 79, doc="1-based single wait slot code"))
_MEM_PART = (F("coherent", 51), F("shared", 33), F("private", 49), F("gpr_base", 39),
             F("reg_hi", 44), F("has_index", 41), F("index_rel", 42), F("byte", 74),
             F("comps", 37, 38, 43, 65), F("scale", 61, 62, 71),
             F("offset", 53, 54, 55, 56, 57, 58, 59, 60, 104, 105, 106, 107, 108, 109, 110, 111),
             F("wait", 45, 46, 47, 77, 78, 79, 94, 95, doc="1-based single wait slot code"))
form("mem_load8", 8, "07 00 03 00 18 02 10 40",
     *_MEM_HEAD, *_MEM_PART8, F("slot", 35, 36, 52),
     family="memory", doc="compact 8B device/threadgroup/thread load (bit 63 = 0)")
form("mem_store8", 8, "07 00 03 00 01 00 10 00",
     *_MEM_HEAD, *_MEM_PART8, F("data_rel", 52),
     family="memory", doc="compact 8B device/threadgroup/thread store (bit 63 = 0)")
form("mem_load10", 10, "07 00 03 00 18 02 10 80 00 00",
     *_MEM_HEAD, *_MEM_PART10, F("slot", 35, 36, 52),
     family="memory", doc="compact 10B load for 8/16-bit stride (bit 63 = 1, bit 64 = 0)")
form("mem_store10", 10, "07 00 03 00 01 00 10 80 00 00",
     *_MEM_HEAD, *_MEM_PART10, F("data_rel", 52),
     family="memory", doc="compact 10B store for 8/16-bit stride (bit 63 = 1, bit 64 = 0)")
form("mem_load", 14, "07 00 03 00 18 02 10 c0 41 00 80 00 00 00",
     *_MEM_HEAD, *_MEM_PART, F("slot", 35, 36, 52),
     family="memory", doc="device/threadgroup/thread load")
form("mem_store", 14, "07 00 03 00 01 00 10 80 01 00 00 00 00 00",
     *_MEM_HEAD, *_MEM_PART, F("data_rel", 52),
     family="memory", doc="device/threadgroup/thread store")
form("atomic", 12, "07 00 03 00 00 00 04 80 10 00 00 00",
     F("reg", 4, 5, 6, 7, 22, 23), F("w32", 3), F("base", 9, 10, 11, 12, 13, 14, 15),
     F("index", 25, 26, 27, 28, 29, 30, 31),
     F("reg_hi", 44), F("returning", 32), F("shared", 33), F("indirect", 39), F("has_index", 41),
     F("index_rel", 42), F("slot", 35, 36, 52), F("op", 37, 43, 51, 92), F("scale", 62),
     F("data", 73, 74, 75, 76, 77, 78, 79), F("data_rel", 71), F("wait", 45, 46, 47, 93, 94, 95),
     family="memory")

form("spill_store", 8, "23 00 07 00 26 e0 a4 02",
     F("slot", 4, 59, 60, 7, 61, 23, 19, 20, 62), F("src", 9, 27, 28, 29, 30, 31, 48),
     F("src_rel", 34), F("prod", 44, 45, 46), F("wait", 10, 11, 12, 13, 14, 63),
     family="memory", doc="spill to word slot")
form("spill_load", 8, "24 80 21 02 22 00 ad 02",
     DST, F("slot", 9, 27, 28, 25, 30, 31, 29, 49, 62), F("prod", 40, 41, 42),
     F("wait", 10, 11, 12, 13, 14, 63),
     family="memory", doc="fill from word slot")

# Control flow.  Stack ops: op 1 push, 3 pop, 5 else, 7 loop update.
for _op, _name in ((1, "push"), (3, "pop"), (5, "else"), (7, "loop_update")):
    _pc = 0x40_03_00 if _op in (3, 5) else 0
    _b = ones(4, b0=(_op << 4) | 0x0e, b3=0x0e) | (_pc << 0)
    _f = [F("count", 7, 19, doc="count&3: 0->(0,1) 1->(0,0) 2->(1,0) 3->(1,1)"),
          F("source", 12, 13, 14), F("invert", 17)]
    if _op == 1:
        _f.append(F("brk", 20))
    form(f"cf_{_name}", 4, _b, *_f, family="control", doc="execution-mask stack op")
    form(f"cf_{_name}_ext", 8, _b | (1 << 16), *_f,
         F("count_hi", 32, 33, 34, 35, 36, 37, 38, 39),
         family="control", doc="execution-mask stack op, count >= 4")
_DISP = (7, 12, 13, 14, 17, 19, 21, 22, 23, 8, 9, 10, 11, 28, 32, 33, 34, 35, 36,
         48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 62, 63,
         64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78)
for _op, _name in ((3, "jmp_exec_none"), (5, "jmp_exec_any"), (7, "call")):
    form(_name, 10, ones(10, b0=(_op << 4) | 0x0e, b2=0x11, b3=0x0e),
         F("disp", *_DISP, doc="signed byte displacement >> 1"),
         family="control", doc="pc-relative branch")
form("stop", 4, "0e 00 00 00", family="control")
form("abi_return", 8, "27 00 04 00 20 00 a5 02", WAIT8, family="control")
form("wait2", 2, "06 00", F("wait", 10, 11, 12, 13, 14, 15), family="sync")
for _cls, _doc in ((0x04, "release"), (0x05, "acquire"), (0x06, "fence / wait"),
                   (0x26, "block store wait")):
    form(f"sync{_cls:02x}", 6, ones(6, 0, 1, 2, b3=_cls),
         F("b3", 3), F("op", 4, 5, 6, 7), F("arg", 8, 9, 10, 11, 12, 13, 14, 15),
         F("wait", 42, 43, 44, 45, 46, 47), family="sync", doc=_doc)

# Texture sample / fetch: 10 bytes, 14 with bit 64, 22 with bits 64 and 80.
TEX_MODE_BITS = (8, 9, 34, 48, 49, 75, 76, 81)
_TEX10 = (F("dst", 4, 5, 6, 7, 22, 23, 60), F("wait", 10, 11, 12, 13),
          F("retire", 18, doc="last texture op: retire helper lanes"), F("fetch", 19),
          F("lod_query", 24), F("pub", 25, 26, 27, 28, 29, 30, 31),
          F("slot", 35, 36, 52), F("slot_copy", 39, 57, 58),
          F("smp_bindless", 37), F("smp_direct", 38),
          F("smp", 40, 41, 42, 43, 71, 72, 73, 74), F("tex", 51, 44, 45, 46, 67, 68, 69, 70),
          F("last", 47), F("comp", 53, 54), F("multi", 59, doc="comp is count-1 rather than index"),
          F("tex_bindless", 55), F("tex_direct", 56),
          F("pub_id", 61, 62, 63, 77, doc="coordinate publication id"))
_TEX14 = (F("mask_ext", 65), F("gather", 84), F("ext96", *range(96, 108)))
_TEX22 = (F("offset_en", 111), F("offset", *range(112, 124)), F("sparse", 127),
          F("filtered", 143, doc="set on non-compare, non-gather samples"))
form("tex10", 10, ones(10, 0, 1, 2, 3, 17, 20, 32), F("mode", *TEX_MODE_BITS[:7]), *_TEX10,
     family="texture", doc="texture sample/fetch; mode = dim/lod/compare/offset index")
form("tex14", 14, ones(14, 0, 1, 2, 3, 17, 20, 32, 64), F("mode", *TEX_MODE_BITS), *_TEX10,
     *_TEX14, family="texture")
form("tex22", 22, ones(22, 0, 1, 2, 3, 17, 20, 32, 64, 80), F("mode", *TEX_MODE_BITS), *_TEX10,
     *_TEX14, *_TEX22, family="texture")

form("image_store", 18, "25 04 11 04 24 20 a0 02 00 80 00 8c 00 20 08 00 01 00",
     F("float", 4), F("index", 82, 64, 24, 67, 68, 69, 80, 81, 72, doc="2*gpr"),
     F("rel92", 92), F("rel85", 85), F("w16", 25), F("w32", 26), F("dim27", 27), F("b44", 44),
     F("b70", 70), F("b71", 71), F("dim91", 91), F("b128", 128),
     F("mode", 113, 114, 115), F("pub", 125, 126, 127, doc="publication base / 2"),
     F("lod", 117, 118, 119, 120),
     family="image")

form("iter", 10, "27 00 04 0a 22 20 aa 02 10 02",
     DST, F("dst_cache", 35), F("coef", 8, 9, 28, 29, 31, 30, 64),
     F("pos", 65, 66, 67, 68, 69, 70, 71), F("center", 73), F("pos_rel", 74),
     F("hint75", 75, doc="hardware-verified non-functional hint bit"),
     F("retire", 52, doc="early helper-lane retirement when no derivatives"),
     family="varying", doc="perspective-correct varying interpolation")
form("iter_flat", 8, "27 00 04 00 11 00 a6 42",
     DST, F("coef", 44, 45, 46, 47, 24, 26, 31), F("slot", 40, 41, 42),
     F("dst_cache", 37), F("retire", 52),
     family="varying", doc="flat varying load (3 words)")
form("interpolation_position", 10, "27 00 04 1a 2a 00 ab 02 00 00",
     DST, WAIT6, F("src", 9, 29, 30, 31, 47, 64, 65), F("sample", 73), F("src_rel", 21),
     family="varying")
form("vary_store", 8, "35 00 33 00 24 00 a0 02",
     WAIT8, F("slot", 8, 9, 27, 28, 25, 24, 31, 29),
     F("pub", 59, 60, 61, 62, 35, 36, 39, 40),
     F("hint19", 19, doc="hardware-verified non-functional hint"),
     F("hint20", 20, doc="hardware-verified non-functional hint"),
     F("hint46", 46, doc="hardware-verified non-functional hint"),
     F("hint47", 47, doc="hardware-verified non-functional hint"),
     family="varying", doc="vertex output store from publication")
form("zs_emit", 8, "25 00 12 00 20 00 a0 02",
     WAIT8, F("depth_stencil", 18), F("stencil", 24), F("both", 23),
     family="fragment", doc="coverage / depth / stencil emit")
form("tile_store", 14, "27 00 05 02 21 01 ad 02 00 00 61 00 00 00",
     DST, WAIT8, F("off", 65, 67, 68, 69, 70), F("smask", 8, 9, 66, 35, 76, 31, 87, 88),
     F("smask_imm", 91), F("smask_b92", 92), F("src_rel", 80),
     F("hint90", 90, doc="hardware-verified non-functional hint"),
     F("hint94", 94, doc="hardware-verified non-functional hint"),
     family="tile")
form("tile_load", 14, "27 00 05 02 01 80 bc 02 00 00 40 00 20 00",
     DST, WAIT8, F("off", 65, 67, 68, 69, 70), F("smask", 8, 9, 66, 98, 76, 31, 87, 88),
     F("smask_imm", 91), F("smask_b92", 92), F("slot", 40, 41, 42),
     family="tile")
form("block_image_store", 12, "25 00 05 00 24 00 a0 12 00 00 00 00",
     WAIT8, F("ms", 61), F("b59", 59), F("tex", 82, 64, 24, 67), F("tag", 46, 47, 19),
     F("b20", 20), F("imm", 77, 78, 79), F("kind", 88, 89, 90, 91, 92, 93, 94, 95),
     family="tile")
form("derivative", 10, "27 00 00 0a 23 20 aa 02 10 00",
     DST, WAIT8, F("src", 9, 28, 29, 31, 30, 64, 65), F("dy", 50), F("sat", 76),
     family="alu")
form("unpack_norm", 10, "27 00 00 18 21 00 a8 02 10 00",
     DST, WAIT8, F("src", 8, 9, 29, 30, 31, 47, 64, 65), F("dst_w32", 25),
     F("kind", 67, 70, 71, 73), F("b68", 68), F("src_rel", 34),
     family="alu")
form("norm_pack", 12, "27 00 00 02 21 80 a9 02 00 00 00 00",
     DST, WAIT8, F("pair", 24), F("x", 8, 9, 27, 28, 29, 30, 31, 65), F("x_w16", 67),
     F("x_w32", 68), F("y", 70, 71, 39, 73, 74, 75, 76, 42), F("y_w16", 79), F("y_w32", 80),
     F("fmt", 86, 87, 94), F("x_rel", 69), F("y_rel", 41),
     family="alu")
_PF_COMMON = (DST, WAIT8, F("s0", 9, 29, 30, 31, 47, 64, 65), F("s1", 71, 72, 73, 74, 75, 76, 77),
              F("s2", 97, 98, 99, 100, 69, 87, 88), F("s0_rel", 34), F("s1_rel", 85),
              F("s2_rel", 94))
form("pack_rgb10a2", 16, "27 00 00 1a 26 00 ad 02 10 00 21 4c 00 20 00 00",
     *_PF_COMMON, F("s3", 101, 105, 102, 104, 106, 107, 112), F("s3_rel", 109),
     family="alu", doc="R10G10B10A2_UNORM pack")
form("pack_rg11b10f", 16, "27 00 00 1a 26 00 ad 02 10 00 21 48 00 30 23 00",
     *_PF_COMMON, family="alu", doc="R11G11B10_FLOAT pack")
form("cube", 14, "27 00 00 00 29 10 a2 02 00 00 00 00 00 c0",
     DST, WAIT8, F("dst_cache", 35),
     F("s0", 65, 74, 75, 76, 96, 97, 99), F("s1", 25, 66, 28, 30, 77, 78, 98),
     F("s2", 9, 47, 27, 29, 31, 70, 71), F("s0_w", 80), F("s1_w", 81), F("s2_w", 82),
     F("s0_rel", 87), F("s1_rel", 86), F("s2_rel", 85),
     F("mode", 45, 73, 79, 83, 84),
     family="alu", doc="cube face / coordinate")
_SG_LANE = F("lane", 70, 71, 72, 73, 74, 75, 76, 77, doc="5-bit imm or reg*2")
for _op, _n in ((0xa8, "shuffle_idx"), (0xa9, "shuffle_xor"), (0xaa, "shuffle_up"),
                (0xab, "shuffle_down"), (0xa0, "quad_shuffle_idx"), (0xa1, "quad_shuffle_xor")):
    form(_n, 10, ones(10, b0=0x27, b2=0x01, b3=0x18, b4=0x20, b6=_op, b7=0x02),
         DST, WAIT8, src8("src", SRC_A7), F("w32", 25), F("src_w32", 67), F("src_rel", 21),
         F("lane_lit", 68, 69), _SG_LANE, F("lane_rel", 79),
         family="subgroup")
form("shuffle_fill_down", 12, "27 00 01 1a 20 00 ad 02 00 00 00 90",
     DST, WAIT8, F("src", 9, 29, 30, 31, 47, 64, 65), F("src_rel", 21),
     F("fill", 81, 86, 67, 82, 83, 87, 88), F("fill_rel", 85),
     F("lane_lit", 68, 69), _SG_LANE, F("lane_rel", 79),
     family="subgroup")
for _op, _n in ((0xa0, "and"), (0xa1, "or"), (0xa2, "xor"), (0xa3, "iadd"), (0xa4, "imin"),
                (0xa5, "imax"), (0xa6, "umin"), (0xa7, "umax"), (0xa8, "hadd"), (0xab, "fmin"),
                (0xac, "fadd"), (0xad, "fmul"), (0xaf, "fmax")):
    form(f"reduce_{_n}", 10, ones(10, b0=0x27, b3=0x08, b4=0x23, b5=0x80, b6=_op, b7=0x02),
         DST, WAIT8, F("simd", 18), F("w32", 25), F("b47", 47), src8("src", SRC_B7),
         F("float", 67), F("signed", 70), F("inclusive", 73), F("src_rel", 34),
         family="subgroup", doc="subgroup / quad reduce or prefix scan")
form("ballot", 12, "27 00 00 18 21 00 ae 02 00 00 00 00",
     DST, WAIT8, F("w32", 25), F("src", 9, 29, 30, 31, 47, 64, 65), F("src_w32", 67),
     F("src_rel", 34), F("cmp", 68, 69, 83, 90),
     family="subgroup", doc="ballot of src != 0")
form("fadd_native", 12, "21 00 04 0a 22 20 a0 02 00 00 12 00",
     DST, WAIT8, F("dst_cache", 35),
     F("a", 82, 83, 65, 67, 68, 69, 70, 71), F("a_w32", 84), F("a_w16", 86),
     F("a_uniform", 73), F("a_rel", 75),
     F("b", 8, 9, 28, 29, 31, 30, 80, 48), F("b_w16", 50), F("b_uniform", 51), F("b_rel", 66),
     F("a_neg", 21), F("b_neg", 90), F("a_abs", 94), F("b_abs", 79), F("sat", 76),
     family="alu", doc="f32 add with modifiers")
form("fmul_native", 14, "21 00 05 10 22 80 a0 02 18 00 00 00 00 10",
     DST, WAIT8, F("dst_cache", 35),
     F("a", 8, 9, 29, 30, 31, 97, 64, 48), F("a_w16", 50), F("a_rel", 66),
     F("b", 70, 71, 72, 73, 74, 75, 76, 77), F("b_w32", 67), F("b_w16", 79),
     F("b_uniform", 83), F("b_rel", 85),
     F("neg", 21), F("a_abs", 82), F("b_abs", 91), F("sat", 89),
     family="alu", doc="f32 multiply with modifiers")
form("mov_uniform", 8, "23 00 07 02 22 a0 ac 02",
     DST, WAIT8, F("uniform", 9, 27, 28, 29, 30, 31, 48, 49),
     family="alu", doc="GPR = uniform")
form("pub_mov8", 8, "23 00 07 02 22 80 a4 02",
     DST, WAIT8, F("src", 9, 27, 28, 29, 30, 31, 48), F("src_cache", 15),
     F("src_rel", 34), F("slot", 40, 41, 42, doc="producer scoreboard slot"),
     family="alu", doc="compact 8B publication write: pub = GPR")
form("pub_zero8", 8, "23 00 06 02 20 80 a0 02",
     DST, WAIT8, F("slot", 40, 41, 42, doc="producer scoreboard slot"),
     family="alu", doc="compact 8B publication zero: pub = 0")
RT_SRC = F("src", 45, 46, 47, 62, 26, 31, 8)
RT_X = F("x", 85, 87, 88, 89, 90, 91)
_RT_R1 = (DST, WAIT8, RT_SRC, RT_X, F("d_hi", 24),
          F("gb", 25, 27, 29, 30, doc="granularity/bank bits (byte 3 bits 1,3,5,6)"),
          F("s_unif", 36, doc="1 = src is uniform index, 0 = GPR"),
          F("b4_flags", 32, 34, 35, 37, 38, 39,
            doc="byte 4 flags excl. fixed bit 1 and s_unif"),
          F("x_en", 65, doc="enable X index register"),
          F("sp", 74, 75, doc="RT address space (0=cfg/ctrl, 2=local RAM, 3=clique leaf)"),
          F("off", 76, 77, 78, 79, 68, 69, 70, 71, doc="byte offset"),
          F("sub", 80, 81, 82, 83, doc="width sub-code (bit 80 is D release on write)"),
          F("b10_6", 86, doc="instanced X2 +0x100 bank select"),
          F("sp3_hdr64", 92, doc="sp=3 64-bit header mode"),
          F("b12_mode", 96, 97, doc="1 = standard, 2 = cfg write"),
          F("b13_hi", 111, doc="1 unless B13_04 mode"))
form("rt_read", 16, "27 00 01 00 02 00 a8 02 00 00 00 00 01 84 00 00",
     *_RT_R1, F("slot", 40, 41, 42, doc="producer scoreboard slot (0..5)"),
     F("b5_flags", 43, 44, doc="byte 5 flags (bits 3..4)"),
     F("ext", *range(112, 128), doc="16-bit extended control word"),
     family="rt", doc="RT local/cfg/clique read (1..4 words)")
form("rt_write", 14, "27 00 01 00 02 00 a9 02 00 00 00 00 01 84",
     *_RT_R1, F("b5_flags", 40, 41, 42, 43, 44, doc="byte 5 flags (bits 0..4)"),
     F("wide_wr", 94, doc="count >= 3 words"),
     family="rt", doc="RT local/cfg write (1..4 words)")
form("rt_vote_ae", 14, "27 04 29 01 a2 c1 ae 02 01 00 00 00 00 00",
     F("as_id", *range(72, 80), doc="0x68 + acceleration-structure uniform id"),
     F("reg", 80, 81, 82, 83, 85, doc="even IFT VA register pair base (r0..r30)"),
     F("flags", *range(104, 112), doc="traversal launch flags (byte 13)"),
     family="rt", doc="RT BVH traversal launch / vote")
form("rt_step_read", 16, "07 00 01 08 02 00 88 02 00 70 00 00 01 04 00 00",
     DST, WAIT8, RT_SRC, F("slot", 40, 41, 42),
     family="rt", doc="hardware-verified on M5 Pro via VK_KHR_ray_query")
form("rt_pub_wide", 16, "27 00 21 12 82 00 a8 02 00 00 03 00 01 84 01 00",
     RT_SRC, family="rt", doc="hardware-verified on M5 Pro via VK_KHR_ray_query")
form("rt_vote_af", 8, "27 04 09 00 32 c0 af 02",
     family="rt", doc="hardware-verified on M5 Pro via VK_KHR_ray_query")

form("mma16", 10, ones(10, 0, 1, 2, 5, 16, 18, 33, 37, 53, 55, 57),
     DST, WAIT8, F("a", 26, 27, 28, 25, 24, 31, 29), F("b", 71, 72, 73, 74, 75, 76, 42),
     F("a_rel", 21), F("b_rel", 41), F("chain", 35), F("no_acc", 65), F("int", 48),
     F("a_s8", 70), F("b_s8", 43), F("a_f16", 50), F("b_f16", 62),
     family="matrix", doc="16x16 matrix multiply-accumulate step")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agx_apple10_isa_apple9  # noqa: E402

agx_apple10_isa_apple9.register(form, F, ones)

FORMS_BY_NAME: dict[str, Form] = {}


def _index() -> None:
    FORMS_BY_NAME.clear()
    for f in FORMS:
        FORMS_BY_NAME[f.name] = f


# ---------------------------------------------------------------------------
# Decoder.
# ---------------------------------------------------------------------------

@dataclass
class Decoded:
    form: Form | None
    length: int
    raw: bytes
    values: dict[str, int] = field(default_factory=dict)
    unknown: list[int] = field(default_factory=list)

    def text(self) -> str:
        if self.form is None:
            return f"{self.raw.hex():<44} <unknown>"
        vals = " ".join(f"{k}={v:#x}" if v > 9 else f"{k}={v}"
                        for k, v in self.values.items() if v)
        s = f"{self.raw.hex():<44} {self.form.name:<18} {vals}"
        if self.unknown:
            s += "  !unknown bits " + ",".join(map(str, self.unknown))
        return s


def match(data: bytes, forms: list[Form] | None = None,
          length: int | None = None) -> Decoded:
    best = None
    best_key = None
    for fo in forms or FORMS:
        if length is not None and fo.length != length:
            continue
        if fo.length > len(data):
            continue
        v = int.from_bytes(data[:fo.length], "little")
        diff = (v ^ fo.base) & fo.fixed_mask
        nfixed = bin(fo.fixed_mask).count("1")
        nbad = bin(diff).count("1")
        key = (nbad, -nfixed)
        if best_key is None or key < best_key:
            best_key = key
            best = (fo, v, diff)
    if best is None:
        return Decoded(None, 0, data[:2])
    fo, v, diff = best
    unk = [b for b in range(fo.length * 8) if (diff >> b) & 1]
    return Decoded(fo, fo.length, data[:fo.length],
                   {f.name: f.get(v) for f in fo.fields}, unk)


def decode_exact(data: bytes, length: int | None = None) -> Decoded | None:
    d = match(data, length=length)
    return d if d.form is not None and not d.unknown else None


def decode_stream(data: bytes, max_unknown: int = 0) -> list[Decoded]:
    out = []
    pos = 0
    while pos < len(data):
        d = match(data[pos:])
        if d.form is None or len(d.unknown) > max_unknown:
            out.append(Decoded(None, 0, data[pos:pos + 16]))
            break
        out.append(d)
        pos += d.length
        if d.form.name == "stop":
            break
    return out


# ---------------------------------------------------------------------------
# Mach-O / metallib extraction.
# ---------------------------------------------------------------------------

def _macho_sections(buf: bytes):
    magic = struct.unpack_from("<I", buf, 0)[0]
    if magic != 0xFEEDFACF:
        return
    ncmds = struct.unpack_from("<I", buf, 16)[0]
    off = 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", buf, off)
        if cmd == 0x19:
            nsects = struct.unpack_from("<I", buf, off + 64)[0]
            s = off + 72
            for _ in range(nsects):
                sect = buf[s:s + 16].rstrip(b"\0").decode()
                seg = buf[s + 16:s + 32].rstrip(b"\0").decode()
                _, size_, offset = struct.unpack_from("<QQI", buf, s + 32)
                yield seg, sect, buf[offset:offset + size_]
                s += 80
        off += size


def _macho_symbols(buf: bytes) -> dict[str, int]:
    syms = {}
    ncmds = struct.unpack_from("<I", buf, 16)[0]
    off = 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", buf, off)
        if cmd == 0x2:
            symoff, nsyms, stroff, _ = struct.unpack_from("<IIII", buf, off + 8)
            for i in range(nsyms):
                n_strx, _, _, _, n_value = struct.unpack_from("<IBBHQ", buf, symoff + 16 * i)
                end = buf.index(b"\0", stroff + n_strx)
                syms[buf[stroff + n_strx:end].decode(errors="replace")] = n_value
        off += size
    return syms


def gpu_code_from_file(path: Path) -> list[tuple[str, bytes]]:
    buf = path.read_bytes()
    res = []
    for m in re.finditer(rb"\xcf\xfa\xed\xfe", buf):
        sub = buf[m.start():]
        try:
            secs = list(_macho_sections(sub))
        except (struct.error, UnicodeDecodeError, ValueError):
            continue
        for seg, sect, data in secs:
            if seg == "__TEXT" and sect == "__text" and data:
                try:
                    syms = _macho_symbols(sub)
                except (struct.error, ValueError):
                    syms = {}
                start = syms.get("_agc.main", 0)
                res.append((f"macho@{m.start():#x}", data[start:]))
    return res


# ---------------------------------------------------------------------------
# C generation.
# ---------------------------------------------------------------------------

def _cname(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "_", s).upper()


def render_header() -> str:
    out = ["/* Generated by agx_apple10_isa.py; do not edit. */",
           "#pragma once", "#include <stdbool.h>", "#include <stdint.h>", "",
           "struct agx_apple10_field { const char *name; uint8_t count; const uint8_t *bits; };",
           "struct agx_apple10_form {",
           "   const char *name;",
           "   uint8_t length;",
           "   uint8_t nr_fields;",
           "   const uint8_t *base;",
           "   const uint8_t *fixed_mask;",
           "   const struct agx_apple10_field *fields;",
           "};", "",
           "enum agx_apple10_form_id {"]
    for fo in FORMS:
        out.append(f"   AGX_APPLE10_FORM_{_cname(fo.name)},")
    out.append("   AGX_APPLE10_FORM_COUNT,\n};\n")
    for fo in FORMS:
        n = _cname(fo.name)
        out.append(f"#define AGX_APPLE10_{n}_LENGTH {fo.length}")
        out.append(f"static const uint8_t agx_apple10_{fo.name}_init[{fo.length}] = {{"
                   + ", ".join(f"0x{b:02x}" for b in fo.base.to_bytes(fo.length, "little")) + "};")
        for f in fo.fields:
            out.append(f"static const uint8_t agx_apple10_{fo.name}_{f.name}[{f.width}] = {{"
                       + ", ".join(map(str, f.bits)) + "};")
        out.append("")
    out += ["#ifdef __cplusplus", "extern \"C\" {", "#endif", "",
            "extern const struct agx_apple10_form agx_apple10_forms[AGX_APPLE10_FORM_COUNT];", "",
            "struct agx_apple10_decoded {",
            "   int form;",
            "   unsigned length;",
            "   unsigned nr_unknown;",
            "   uint32_t values[32];",
            "};", "",
            "bool agx_apple10_decode(const uint8_t *bytes, unsigned avail, int length,",
            "                        struct agx_apple10_decoded *out);",
            "unsigned agx_apple10_encode(int form, const uint32_t *values, uint8_t *bytes);",
            "int agx_apple10_field_index(int form, const char *name);",
            "", "#ifdef __cplusplus", "}", "#endif", ""]
    return "\n".join(out)


def render_source() -> str:
    out = ["/* Generated by agx_apple10_isa.py; do not edit. */",
           '#include "agx_apple10_isa.h"', "#include <string.h>", ""]
    for fo in FORMS:
        out.append(f"static const uint8_t {fo.name}_mask[{fo.length}] = {{"
                   + ", ".join(f"0x{b:02x}" for b in fo.fixed_mask.to_bytes(fo.length, "little"))
                   + "};")
        out.append(f"static const struct agx_apple10_field {fo.name}_fields[{max(1, len(fo.fields))}] = {{")
        for f in fo.fields:
            out.append(f'   {{"{f.name}", {f.width}, agx_apple10_{fo.name}_{f.name}}},')
        out.append("};")
    out.append("const struct agx_apple10_form agx_apple10_forms[AGX_APPLE10_FORM_COUNT] = {")
    for fo in FORMS:
        out.append(f'   {{"{fo.name}", {fo.length}, {len(fo.fields)}, agx_apple10_{fo.name}_init, '
                   f"{fo.name}_mask, {fo.name}_fields}},")
    out.append("};")
    out.append(r"""
static inline unsigned
get_bit(const uint8_t *b, unsigned i)
{
   return (b[i / 8] >> (i % 8)) & 1u;
}

bool
agx_apple10_decode(const uint8_t *bytes, unsigned avail, int length,
                   struct agx_apple10_decoded *out)
{
   int best = -1;
   unsigned best_bad = ~0u, best_fixed = 0;
   for (unsigned f = 0; f < AGX_APPLE10_FORM_COUNT; ++f) {
      const struct agx_apple10_form *fo = &agx_apple10_forms[f];
      if (fo->length > avail || (length >= 0 && fo->length != (unsigned)length))
         continue;
      unsigned bad = 0, fixed = 0;
      for (unsigned i = 0; i < fo->length; ++i) {
         bad += __builtin_popcount((bytes[i] ^ fo->base[i]) & fo->fixed_mask[i]);
         fixed += __builtin_popcount(fo->fixed_mask[i]);
      }
      if (bad < best_bad || (bad == best_bad && fixed > best_fixed)) {
         best = f;
         best_bad = bad;
         best_fixed = fixed;
      }
   }
   memset(out, 0, sizeof(*out));
   out->form = best;
   if (best < 0)
      return false;
   const struct agx_apple10_form *fo = &agx_apple10_forms[best];
   out->length = fo->length;
   out->nr_unknown = best_bad;
   for (unsigned i = 0; i < fo->nr_fields; ++i) {
      uint32_t v = 0;
      for (unsigned j = 0; j < fo->fields[i].count; ++j)
         v |= get_bit(bytes, fo->fields[i].bits[j]) << j;
      out->values[i] = v;
   }
   return best_bad == 0;
}

unsigned
agx_apple10_encode(int form, const uint32_t *values, uint8_t *bytes)
{
   const struct agx_apple10_form *fo = &agx_apple10_forms[form];
   memcpy(bytes, fo->base, fo->length);
   for (unsigned i = 0; i < fo->nr_fields; ++i) {
      for (unsigned j = 0; j < fo->fields[i].count; ++j) {
         const unsigned b = fo->fields[i].bits[j];
         if ((values[i] >> j) & 1u)
            bytes[b / 8] |= 1u << (b % 8);
         else
            bytes[b / 8] &= ~(1u << (b % 8));
      }
   }
   return fo->length;
}

int
agx_apple10_field_index(int form, const char *name)
{
   const struct agx_apple10_form *fo = &agx_apple10_forms[form];
   for (unsigned i = 0; i < fo->nr_fields; ++i) {
      if (!strcmp(fo->fields[i].name, name))
         return i;
   }
   return -1;
}
""")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------

def _print_stream(label: str, data: bytes, verbose_unknown: int) -> tuple[int, int]:
    print(f"== {label} ({len(data)} bytes)")
    n = bad = 0
    pos = 0
    for d in decode_stream(data, max_unknown=verbose_unknown):
        print(f"  {pos:5x}: {d.text()}")
        pos += d.length
        n += 1
        bad += d.form is None or bool(d.unknown)
    return n, bad


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-h", type=Path)
    p.add_argument("--out-c", type=Path)
    p.add_argument("--hex", nargs="*", help="decode hex byte streams")
    p.add_argument("--file", nargs="*", type=Path,
                   help="decode GPU code in Mach-O / metallib files")
    p.add_argument("--probe-json", nargs="*", type=Path,
                   help="decode g17s-probe.py result JSON")
    p.add_argument("--corpus", type=Path,
                   help="check 'A10C op handles hex' lines decode exactly")
    p.add_argument("--allow-unknown", type=int, default=0,
                   help="continue a stream past forms with up to N unknown bits")
    p.add_argument("--forms", action="store_true", help="list forms and fields")
    a = p.parse_args(argv)
    _index()
    if a.out_h:
        a.out_h.write_text(render_header() + "\n", encoding="utf-8")
    if a.out_c:
        a.out_c.write_text(render_source() + "\n", encoding="utf-8")
    if a.forms:
        for fo in FORMS:
            print(f"{fo.name:<20} {fo.length:2d}B {fo.family:<8} fixed={bin(fo.fixed_mask).count('1')}")
            for f in fo.fields:
                print(f"    {f.name:<12} {','.join(map(str, f.bits))}")
    for h in a.hex or []:
        _print_stream("hex", bytes.fromhex(h), a.allow_unknown)
    for path in a.file or []:
        for label, data in gpu_code_from_file(path):
            _print_stream(f"{path}:{label}", data, a.allow_unknown)
    for path in a.probe_json or []:
        for e in json.loads(path.read_text()):
            for prog in e.get("programs", []):
                _print_stream(f"{e['name']}:{prog.get('stage')}",
                              bytes.fromhex(prog["main"]), a.allow_unknown)
    if a.corpus:
        return check_corpus(a.corpus)
    return 0


def check_corpus(path: Path) -> int:
    from collections import Counter, defaultdict
    bad = Counter()
    total = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        op, raw = parts[1], bytes.fromhex(parts[3])
        total[op] += 1
        pos = 0
        ok = True
        while pos < len(raw):
            d = match(raw[pos:])
            if d.form is None or d.unknown or d.length == 0:
                ok = False
                if len(examples[op]) < 3:
                    examples[op].append(f"{raw.hex()} @{pos}: {d.text()}")
                break
            pos += d.length
        if ok and pos != len(raw):
            ok = False
        if not ok:
            bad[op] += 1
    for op in sorted(total, key=lambda o: -bad[o]):
        if bad[op]:
            print(f"op {op}: {bad[op]}/{total[op]} fail")
            for e in examples[op]:
                print("    " + e)
    nb = sum(bad.values())
    print(f"{sum(total.values()) - nb}/{sum(total.values())} corpus entries decode exactly")
    return 1 if nb else 0


if __name__ == "__main__":
    sys.exit(main())
