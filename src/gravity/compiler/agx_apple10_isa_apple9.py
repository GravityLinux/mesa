# Copyright 2026 The Asahi Linux Contributors
# SPDX-License-Identifier: MIT
"""Apple9 instruction forms that Apple10 still executes."""


def register(form, F, ones):
    R6 = lambda lo: tuple(range(lo, lo + 6))

    def src(n, w, lo, hi, cache, disc, file=None):
        out = []
        if w is not None:
            out.append(F(f"{n}_w32", w, doc="1 = 32-bit source; literal bit 0"))
        out.append(F(n, *R6(lo), *((hi,) if hi is not None else ()),
                     doc="GPR; uniform: index bits 0-5,7"))
        if cache is not None:
            out.append(F(f"{n}_cache", cache, doc="cache hint; uniform: 1 = literal"))
        if disc is not None:
            out.append(F(f"{n}_discard", disc, doc="last use; uniform: index bit 6"))
        if file is not None:
            out.append(F(f"{n}_uniform", file, doc="uniform or literal operand"))
        return out

    DST6 = F("dst", 4, 5, 6, 7, 22, 23, doc="GPR r0..r63")
    DST_S2 = F("dst", 4, 5, 6, 7, 22, 23, 44)
    DST_S4 = F("dst", 4, 5, 6, 7, 22, 23, 60)
    DST_C = F("dst_cache", 21)
    SLOT4 = F("wait", 29, 30, 31, doc="1-based wait slot")
    W45 = F("wait", 45, 46, 47, doc="1-based wait slot")
    W61 = F("wait", 61, 62, 63, doc="1-based wait slot")
    WM45 = F("wait", 45, 46, 47, 61, 62, 63, doc="wait mask, slots 0..5")
    WM61 = F("wait", 61, 62, 63, 77, 78, 79, doc="wait mask, slots 0..5")

    S2A = src("a", 8, 9, 40, 15, 19, 39)
    S2B = src("b", 24, 25, 42, 31, 20, 41)
    S4A = src("a", 8, 9, 56, 15, 19, 55)
    S4B = src("b", 24, 25, 58, 31, 20, 57)
    S4C = src("c", None, 41, 38, 47, 39, 37) + [
        F("c_hi16", 40, doc="half source high; literal bit 0"), F("c_w32", 49)]

    form("a9_mov4_zero", 4, 0x0b, DST6, DST_C, F("dst_uniform", 26, doc="uniform or cr"),
         family="alu", doc="d = 0")
    form("a9_mov4", 4, ones(4, 16, b0=0x0b), DST6, DST_C, F("dst_uniform", 26, doc="uniform or cr"),
         F("src", *R6(9), 28), F("src_cache", 15), F("src_discard", 19), SLOT4,
         family="alu", doc="d = GPR")
    form("a9_mov4_uniform", 4, ones(4, 16, 27, b0=0x0b), DST6, DST_C,
         F("src", *R6(9), 19, 28, doc="uniform u0..u255"), SLOT4,
         family="alu", doc="d = uniform")
    form("a9_mov4_half_zero", 4, 0x03, DST6, DST_C, F("dst_hi", 24),
         family="alu", doc="d.h = 0")
    form("a9_mov4_half", 4, ones(4, 16, b0=0x03), DST6, DST_C, F("dst_hi", 24),
         F("src_hi", 8), F("src", *R6(9), 28), F("src_cache", 15), F("src_discard", 19), SLOT4,
         family="alu", doc="d.h = s.h")
    BIN4 = (DST6, DST_C, F("a", *R6(9)), F("a_cache", 15), F("a_discard", 19),
            F("b", *R6(25)), F("b_cache", 31), F("b_discard", 20))
    for op, n in ((2, "and4"), (3, "xor4"), (4, "or4")):
        form(f"a9_{n}", 4, ones(4, 8, 24, b0=0x0b) | (op << 16), *BIN4,
             family="alu", doc="r0..r63 bitwise")
    form("a9_fadd4", 4, ones(4, 8, 24, b0=0x09), *BIN4, family="alu", doc="d = a + b")
    form("a9_fmul4", 4, ones(4, 8, 16, 24, b0=0x09), *BIN4, family="alu", doc="d = a * b")
    form("a9_ffma4_acc", 4, ones(4, 8, 17, 24, b0=0x09), *BIN4,
         family="alu", doc="d = a * b + d")
    form("a9_ffma4_mul", 4, ones(4, 8, 16, 17, b0=0x09), *BIN4,
         family="alu", doc="d = a * d + b")
    HBIN4 = (DST6, DST_C, F("dst_hi", 3), F("a", 8, *R6(9), doc="reg*2+hi"),
             F("a_cache", 15), F("a_discard", 19), F("b", 24, *R6(25), doc="reg*2+hi"),
             F("b_cache", 31), F("b_discard", 20))
    form("a9_hfma4_acc", 4, ones(4, 17), *HBIN4, family="alu", doc="d = a * b + d")
    form("a9_hfma4_mul", 4, ones(4, 16, 17), *HBIN4, family="alu", doc="d = a * d + b")

    form("a9_imm2", 2, 0x0c, F("dst", 4, 5, 6, 7), F("value", 8, 9, 10, 11, 12, 13, 14),
         family="alu", doc="r0..r15 = 7-bit literal")
    IMM_DST = F("dst", 4, 5, 6, 7, 22, 23, 19)
    form("a9_imm8", 8, ones(8, b0=0x0c, b1=0x80, b2=0x02), IMM_DST,
         F("value", *range(8, 15), 33, 34, 35, 36, 42, 43, *range(48, 60), *range(25, 32)),
         family="alu", doc="32-bit literal")
    form("a9_imm8_half", 8, ones(8, b0=0x04, b1=0x80, b2=0x02), IMM_DST, F("dst_hi", 18),
         F("value", *range(8, 15), 33, 34, 35, 36, 42, 43, 48, 49, 50),
         family="alu", doc="16-bit literal")
    PSLOT = F("slot", 29, 30, 31, doc="producer slot")
    form("a9_get_sr16", 4, ones(4, b0=0x04, b2=0x10, b3=0x06), DST6, F("sr", *range(8, 16)),
         F("dst_hi", 18), PSLOT, family="alu", doc="16-bit special register")
    form("a9_get_sr16_8", 8, ones(8, b0=0x04, b2=0x11, b3=0x06), DST_S4, F("sr", *range(8, 16)),
         F("dst_hi", 18), PSLOT, family="alu", doc="16-bit special register")
    form("a9_get_sr", 4, ones(4, 15, b0=0x0c, b3=0x06), DST6,
         F("sr", *range(8, 15), 18, 19, 20, 21), PSLOT,
         family="alu", doc="32-bit special register (bit 15=1 separates from a9_imm2)")
    form("a9_get_sr_8", 8, ones(8, 15, b0=0x0c, b2=0x01, b3=0x06), DST_S4,
         F("sr", *range(8, 15), 17, 18, 19, 20, 21), PSLOT,
         family="alu", doc="32-bit special register (bit 15=1 separates from a9_imm2)")

    F2 = (F("dst_w32", 3), DST_S2, DST_C, *S2A, *S2B, F("dst_hi16", 34),
          F("a_hi16", 35, doc="half source high"),
          F("b_hi16", 36, doc="half source high"), F("b_neg", 43))
    F2X = (F("a_neg", 49), F("dst_bf16", 54), F("a_bf16", 55), F("b_bf16", 56),
           F("sat", 57), WM45)
    for op, n in ((4, "fadd"), (5, "fmul")):
        b = ones(6, 0, 3, 8, 24) | (op << 16)
        form(f"a9_{n}6", 6, b, *F2, W45, family="alu", doc=n)
        form(f"a9_{n}_export6", 6, b | (1 << 38),
             F("dst_w32", 3), DST_S2, DST_C, *S2A, *S2B, F("b_neg", 43), W45,
             family="alu", doc=f"{n} compact 6B publication export")
        form(f"a9_{n}8", 8, b | (1 << 32), *F2, *F2X, family="alu", doc=n)
        form(f"a9_{n}_export8", 8, b | (1 << 32) | (1 << 38),
             F("dst_w32", 3), F("dst", 4, 5, 6, 7, 22, 23, 44, 50), DST_C,
             *S2A, *S2B, F("b_neg", 43), F("slot", 58, 59, 60), WM45,
             family="alu", doc=f"{n} publication export")
        L = 10 if n == "fadd" else 12
        form(f"a9_{n}{L}", L, b | (2 << 32), *F2, *F2X, F("a_abs", 64), F("b_abs", 65),
             family="alu", doc=n)
        hb = op << 16
        form(f"a9_h{n[1:]}6", 6, hb, *F2, W45, family="alu", doc=f"fp16 h{n[1:]}")
        form(f"a9_h{n[1:]}8", 8, hb | (1 << 32), *F2, *F2X, family="alu", doc=f"fp16 h{n[1:]}")
        form(f"a9_h{n[1:]}10", 10, hb | (2 << 32), *F2, *F2X, F("a_abs", 64), F("b_abs", 65),
             family="alu", doc=f"fp16 h{n[1:]}")
    form("a9_fmul_project8", 8, ones(8, 0, 3, 8, 24) | (7 << 16),
         F("dst_w32", 3), F("dst", 4, 5, 6, 7, 22, 23, 60), DST_C,
         F("a_w32", 8), F("a", *R6(9), 56), F("a_cache", 15), F("a_discard", 19),
         F("a_uniform", 39),
         F("b_w32", 24), F("b", *R6(25), 58), F("b_cache", 31), F("b_discard", 20),
         F("imm", *range(40, 48), doc="varying component index"),
         F("dst_hi16", 50, doc="high half destination when dst_w32 = 0"),
         F("pub_export", 54, doc="set by Metal for direct publication export"),
         family="alu", doc="perspective-divide multiply (FMUL_PROJECT)")

    # Bit 17 (dst_w32) + bit 3 (dst_hi16) disambiguate min/max from a9_pcmp6:
    # (1,0)=32-bit min/max, (0,hi)=16-bit min/max, (1,1)=a9_pcmp6.
    MM32 = (DST_S2, DST_C, *S2A, *S2B,
            F("unk_18", 18, doc="clear for float literal / negated b"),
            F("a_hi16", 35), F("b_hi16", 36, doc="half source high; literal bit 0"),
            F("b_neg", 43), W45)
    MM16 = (F("dst_hi16", 3), *MM32)
    for sel, n32, n16 in ((0, "fmax", "hmax"), (1, "fmin", "hmin"),
                          (4, "umax", "u16max"), (5, "umin", "u16min"),
                          (6, "imax", "i16max"), (7, "imin", "i16min")):
        form(f"a9_{n32}6", 6, ones(6, 1, 8, 17, 18, 24) | (sel << 32), *MM32,
             family="alu", doc=f"{n32} (32-bit)")
        form(f"a9_{n16}6", 6, ones(6, 1, 18) | (sel << 32), *MM16,
             family="alu", doc=f"{n16} (16-bit)")

    PC = (F("invert", 4), F("bank", 5, 6, 7), F("a_w32", 8), F("a_discard", 19),
          F("b_discard", 20, doc="last use; literal sign / bit 7"), F("b_w32", 24),
          F("b_lit", 31, doc="literal operand"))
    form("a9_pcmp6", 6, ones(6, 1, 3, 8, 17, 21, 24), *PC,
         F("a", *R6(9), 40), F("b", *R6(25), 42), F("cond", 32, 33, 34),
         F("a_hi16", 35), F("b_hi16", 36, doc="half source high; literal bit 0"),
         F("a_uniform", 39), F("b_uniform", 41), W45,
         family="alu", doc="predicate compare")
    form("a9_pcmp10", 10, ones(10, 1, 3, 8, 16, 17, 21, 24, 33, 34), *PC,
         F("a", *R6(9), 56), F("b", *R6(25), 58), F("cond", 48, 49, 50),
         F("a_hi16", 51), F("b_hi16", 52, doc="half source high; literal bit 0"),
         F("a_uniform", 55), F("b_uniform", 57), W61,
         family="alu", doc="predicate compare, extended / loop")

    FMA = (F("dst_w32", 3), DST_S4, DST_C, *S4A, *S4B, *S4C,
           F("c_abs", 35), F("c_neg", 36), F("a_hi16", 51), F("b_hi16", 52),
           F("ab_neg", 59, doc="negate a * b"))
    fb = ones(6, 0, 3, 8, 17, 18, 24)
    form("a9_ffma6", 6, fb, F("dst_w32", 3), DST6, DST_C,
         *src("a", 8, 9, None, 15, 19), *src("b", 24, 25, 38, 31, 20, 37),
         F("c", *R6(41)), F("c_cache", 47), F("c_discard", 39), F("c_hi16", 40),
         F("c_abs", 35), F("c_neg", 36),
         family="alu", doc="d = a * b + c")
    form("a9_ffma8", 8, fb | (1 << 32) | (1 << 49), *FMA, W61, family="alu", doc="d = a * b + c")
    form("a9_ffma10", 10, fb | (2 << 32) | (1 << 49), *FMA, F("c_bf16", 34), F("dst_bf16", 70),
         F("a_bf16", 71), F("b_bf16", 72), F("sat", 73), WM61,
         family="alu", doc="d = a * b + c")
    form("a9_ffma12", 12, fb | (3 << 32) | (1 << 49), *FMA, F("pub_export", 54),
         F("sat", 73), F("a_abs", 80), F("b_abs", 81),
         WM61, family="alu", doc="d = a * b + c")
