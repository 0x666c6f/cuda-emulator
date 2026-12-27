#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify K03 fixed_digits and digit_pair staging at exponent-range boundaries on the CPU emulator."""

import fractions
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
STAGE_CPP = ROOT / "tests" / "fixed_digits" / "stage.cpp"

CONSUMER_PIN = "eff3b1e192c37b7dc3b488ab34ab483c58a8927a"
CONSUMER_TREE = "87f1518fa411f0170a2ec5d301c56be7af2359c8"
LINEAR_RS_PATH = "crates/sparkplug-cuda/tests/linear.rs"
LINEAR_RS_BLOB = "00c12adb82a71746176c5f15bbcde93af59c78c1"
K03_CUH_PATH = "crates/sparkplug-cuda/kernels/k03_linear.cuh"
K03_CUH_BLOB = "67de43c378a9be68f9a0ea90c057b5bc1ace1480"
CONSUMER_SHA256 = {
    LINEAR_RS_PATH: "8e3ef3afafc1ee793f6ffa9f11afdecb544e7afee982e8c44e9db5eb2b92f444",
    K03_CUH_PATH: "b3883b421774d56895ffa6b07f4bae4e98afae70841450fc930a4cc00bf009ef",
    "crates/sparkplug-cuda/kernels/k03_linear.cu": "7e4b3d789f3a46974a450074d8395391819084ea055fbc9a60ef8f87f5bc5fe6",
    "crates/sparkplug-core/src/numerics.rs": "ea9d2de896e747b8790d1320f75f32ddd11684e8a0cade072dc69a148af9f253",
}

VERBATIM_BEGIN = "/* ---- BEGIN VERBATIM k03_linear.cuh (eff3b1e1 lines 188-201) ---- */\n"
VERBATIM_END = "/* ---- END VERBATIM k03_linear.cuh ---- */\n"

OUTER_GUARD = 128
LEFT_IN_GUARD = b"\xd3" * OUTER_GUARD
RIGHT_IN_GUARD = b"\xc7" * OUTER_GUARD
F32 = struct.Struct("<f")
U32 = struct.Struct("<I")
I32 = struct.Struct("<i")
U16 = struct.Struct("<H")
I16 = struct.Struct("<h")
MASK64 = (1 << 64) - 1

# Frozen pre-run SHA-256 digests computed from pure IEEE-754/rational math, never from emulator output.
FROZEN_LINEAR_INPUT_SHA256 = {
    "2^-100": "f1148bc7497c4fb934ebc1eb55e2e5b88432f10df1c48a2f6421d0776d704923",
    "2^+100": "ece18423cfe3c09332d6f18fae1d09211c70a62e0f082a71564187283e672904",
    "subnormal": "06cce3fa04bb8a538835a19e2d6de2705aad94d1ea8bbb45e294ecf06c7dcab4",
    "45_binades": "fb747c6d53c359651423c91f68f9020de1aa13cfab04b7dd9f8b092dde4f2a64",
    "zeros": "e80232b4d18d0bb7e794be263ba937626f383f9917d4b8a737ba893a8f752293",
    "nan": "f09ab61a289aa4ace1c4fc5199e97643c3bdcc6e689de8395a8072803c271761",
    "pos_inf": "3110577b70bc0e64acd758cf41a134cb15482ed3fc29aa4457aec16d59929b5c",
    "neg_inf": "2e17ed501ed33a13f95c6128c3d33917e35086b10df2235e094237b282a8bb1c",
}
FROZEN_LINEAR_CLEAN_SHA256 = {
    "2^-100": "44120bc62a3a44e32f7ff995a8cbe5560f91ba9e7c0685b0989261d82c1ad1a9",
    "2^+100": "ce90d4392831228a66df3f2758993c57fba64c1dae909c03f6e83261f33ea821",
    "subnormal": "f9940dda7fe02e7a78b728f05c8f83f35e8d4f5d3e3f88b297d3814ea1969bd3",
    "45_binades": "86bdac575d85d918bd238b329c3dc3002188c5c4feff92f5599254cb725dda5b",
    "zeros": "8924c43ff4d715b92576d70957e14d077288fdef21261abccfd758dbc5490846",
    "nan": "5c8a46b9867e3f620a97e96ed788913b69091868e6ce874bd882887f13b29df0",
    "pos_inf": "8dc0d1be5462a140ee7d05f29fd904c272350c58e0cd6f5241b0f5add83291ff",
    "neg_inf": "cb96a7b01a0ec41c39e697e59ee044c32b8c8c58ed76fbcfe51cba1a7f3b3822",
}

FROZEN_EDGE_INPUT_SHA256 = "173070eb4ebd70b346c948e7dea9803b68c40cd23dffaace853429e4ad286e09"
FROZEN_EDGE_CLEAN_SHA256 = "eaa35be59da443a9bbf7057546bc21c57f8e9d6a7aea76e2a2d16458d0924e97"
FROZEN_MULTI_INPUT_SHA256 = "ba292c1e46067431eec5ad07e57a7949abc358b0a85678a70f780c931f461cd3"
FROZEN_MULTI_CLEAN_SHA256 = "4d68b2b57e752566b90da4a349eba4d1c8201478f22e15e399de8e62b4b3cd86"

# Predeclared wrong-rounding fault signatures at k03_linear.cuh:193.
FROZEN_FAULTS = {
    "45_binades_trunc_shift": {
        "sha256": "2c9ca78c5bf03f6f0d5d5e90dc24fb7ffd27199b67cc66b48b4f64689b68cbe9",
        "diff_bytes": 415,
        "first_byte": 0,
        "section": "bst[w=0,g=0,S=0,d=0,tt=0]",
        "want_byte": 0x30,
        "got_byte": 0x20,
    },
    "edge_trunc_shift": {
        "sha256": "ffe9bccb88179a1f254475c5782ba10f5d900651a9009b200f5e5e961de8a450",
        "diff_bytes": 110,
        "first_byte": 514,
        "section": "bst[w=128,g=2,S=4,d=0,tt=0]",
        "want_byte": 0xF1,
        "got_byte": 0x00,
    },
    "edge_rne_tie": {
        "sha256": "c3656949a947eb076cc359a7fc28d98d29faec233c202b192581fcb52fbdf7b1",
        "diff_bytes": 63,
        "first_byte": 518,
        "section": "bst[w=129,g=2,S=4,d=0,tt=1]",
        "want_byte": 0xF1,
        "got_byte": 0x00,
    },
    "edge_shift30_zero": {
        "sha256": "8917930d4991c498bf12dd9d0d8b60604e0f7531a399cea3f1068555cdc0d110",
        "diff_bytes": 52,
        "first_byte": 644,
        "section": "bst[w=161,g=2,S=5,d=0,tt=1]",
        "want_byte": 0xF1,
        "got_byte": 0x00,
    },
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git_blob_sha1(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def f32(val):
    return F32.unpack(F32.pack(val))[0]


def u32_of_f32(val):
    return U32.unpack(F32.pack(val))[0]


def f32_to_bf16(val):
    if val != val:
        return 0x7FC0
    bits = u32_of_f32(val)
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16) & 0xFFFF


def f32_slice_to_bf16_bytes(vals):
    return b"".join(U16.pack(f32_to_bf16(v)) for v in vals)


def noise(i):
    """Exact 64-bit usize reproduction of crates/sparkplug-cuda/tests/linear.rs::noise."""
    n = (((i * 2654435761) & MASK64) >> 7) % 20001
    return f32(f32(float(n) / f32(10000.0)) - 1.0)


def bf16_word(sign, exp, frac):
    require(sign in (0, 1) and 0 <= exp <= 255 and 0 <= frac <= 127, "invalid BF16 field")
    return (sign << 15) | (exp << 7) | frac


def build_linear_rs_rows():
    """Exact BF16 input vectors of linear::fixed_point_staging_holds_at_the_edges_of_the_exponent_range."""
    k = 1536
    base = [noise(i + 31) for i in range(k)]

    def scaled(scale):
        sf = f32(scale)
        return f32_slice_to_bf16_bytes([f32(v * sf) for v in base])

    scales5 = (f32(1.0), f32(1e-3), f32(1e-6), f32(1e-9), f32(1e-12))
    wide = [f32(v * scales5[i % 5]) for i, v in enumerate(base)]
    wide[7] = f32(3.0e4)

    rows = [
        ("2^-100", scaled(7.9e-31)),
        ("2^+100", scaled(1.3e30)),
        ("subnormal", scaled(1.0e-39)),
        ("45_binades", f32_slice_to_bf16_bytes(wide)),
        ("zeros", f32_slice_to_bf16_bytes([0.0] * k)),
    ]
    for label, bad_word in (("nan", 0x7FC0), ("pos_inf", 0x7F80), ("neg_inf", 0xFF80)):
        arr = bytearray(f32_slice_to_bf16_bytes(base))
        U16.pack_into(arr, (k // 2) * 2, bad_word)
        rows.append((label, bytes(arr)))
    return rows


def build_edge_groups():
    """16 deterministic 32-column BF16 groups covering subnormals, +-0.0, emax=1/254, shifts 30/31 and NaNs."""
    groups = []

    # g0: emax = 1, pure subnormals and +-0.0.
    g0 = [
        0x0000, 0x8000, 0x0001, 0x8001, 0x0002, 0x8002, 0x003F, 0x803F,
        0x0040, 0x8040, 0x0041, 0x8041, 0x007E, 0x807E, 0x007F, 0x807F,
    ] + [bf16_word(c & 1, 0, 5 + 7 * c) for c in range(16)]
    groups.append(g0)

    # g1: emax = 1, subnormal (e = 0) and smallest-normal (e = 1) seam.
    g1 = [
        0x0000, 0x8000, 0x0001, 0x8001, 0x0040, 0x8040, 0x007F, 0x807F,
        0x0080, 0x8080, 0x0081, 0x8081, 0x00C0, 0x80C0, 0x00FE, 0x80FE,
        0x00FF, 0x80FF,
    ] + [bf16_word(c & 1, c & 1, (11 * c + 3) & 0x7F) for c in range(14)]
    groups.append(g1)

    # g2: emax = 254 extreme finite group scale with distinct first-mismatch columns for each wrong-rounding fault:
    # cols 8..9: sh = 24, +-32.75 (non-tie -> catches trunc_shift at byte 514)
    # cols 10..11: sh = 23, +-64.5 (exact odd tie -> catches rne_tie at byte 518)
    # cols 18..19: sh = 30, +-0.5 (shift-30 survival -> catches shift30_zero at byte 644)
    # cols 24..27: sh = 31, +-255/512 and +-0.25 -> 0
    g2 = [
        bf16_word(0, 254, 127), bf16_word(1, 254, 127),
        bf16_word(0, 254, 0),   bf16_word(1, 254, 0),
        bf16_word(0, 253, 85),  bf16_word(1, 253, 85),
        bf16_word(0, 232, 127), bf16_word(1, 232, 127),
        bf16_word(0, 230, 3),   bf16_word(1, 230, 3),
        bf16_word(0, 231, 1),   bf16_word(1, 231, 1),
        bf16_word(0, 231, 3),   bf16_word(1, 231, 3),
        bf16_word(0, 225, 0),   bf16_word(1, 225, 0),
        bf16_word(0, 225, 64),  bf16_word(1, 225, 64),
        bf16_word(0, 224, 0),   bf16_word(1, 224, 0),
        bf16_word(0, 224, 1),   bf16_word(1, 224, 1),
        bf16_word(0, 224, 127), bf16_word(1, 224, 127),
        bf16_word(0, 223, 127), bf16_word(1, 223, 127),
        bf16_word(0, 223, 0),   bf16_word(1, 223, 0),
        bf16_word(0, 200, 127), bf16_word(1, 200, 127),
        0x0000,                 0x8000,
    ]
    groups.append(g2)

    # g3: emax = 31, sh = 30 1-ULP threshold between e = 1 normal (+-0.5 -> +-1) and e = 0 subnormal (+-127/256 -> 0).
    g3 = [
        bf16_word(0, 31, 0),  bf16_word(1, 31, 0),
        bf16_word(0, 1, 0),   bf16_word(1, 1, 0),
        bf16_word(0, 1, 1),   bf16_word(1, 1, 1),
        bf16_word(0, 1, 127), bf16_word(1, 1, 127),
        bf16_word(0, 0, 127), bf16_word(1, 0, 127),
        bf16_word(0, 0, 64),  bf16_word(1, 0, 64),
        bf16_word(0, 0, 1),   bf16_word(1, 0, 1),
        0x0000,               0x8000,
    ] + [bf16_word(c & 1, 2 + (c % 29), (19 * c + 5) & 0x7F) for c in range(16)]
    groups.append(g3)

    # g4: emax = 32, sh = 30 (e = 2 -> +-1) vs sh = 31 (e = 1 and e = 0 -> 0).
    g4 = [
        bf16_word(0, 32, 0),  bf16_word(1, 32, 127),
        bf16_word(0, 2, 0),   bf16_word(1, 2, 0),
        bf16_word(0, 2, 127), bf16_word(1, 2, 127),
        bf16_word(0, 1, 127), bf16_word(1, 1, 127),
        bf16_word(0, 1, 0),   bf16_word(1, 1, 0),
        bf16_word(0, 0, 127), bf16_word(1, 0, 127),
        bf16_word(0, 0, 1),   bf16_word(1, 0, 1),
        bf16_word(0, 10, 9),  bf16_word(1, 10, 9),
    ] + [bf16_word(c & 1, 3 + (c % 28), (23 * c + 7) & 0x7F) for c in range(16)]
    groups.append(g4)

    # g5: emax = 127, exhaustive sh = 22..31 half-ties and 1-ULP neighbours.
    g5 = [bf16_word(0, 127, 0), bf16_word(1, 127, 0)]
    for sh in range(22, 32):
        e = 127 - sh
        if sh == 22:
            g5.extend([bf16_word(0, e, 9), bf16_word(1, e, 9), bf16_word(0, e, 127)])
        elif sh <= 29:
            half_f = 1 << (sh - 23)
            g5.extend([bf16_word(0, e, half_f), bf16_word(1, e, half_f), bf16_word(sh & 1, e, half_f - 1)])
        elif sh == 30:
            g5.extend([bf16_word(0, e, 0), bf16_word(1, e, 0), bf16_word(1, e, 127)])
        else:
            g5.extend([bf16_word(0, e, 127), bf16_word(1, e, 127), bf16_word(0, e, 0)])
    groups.append(g5)

    # g6: emax = 254 vs extreme shifts sh in 32..253 (32-bit shift UB guard).
    g6 = [bf16_word(0, 254, 127), bf16_word(1, 254, 63)]
    for sh in (32, 33, 34, 63, 64, 65, 95, 96, 127, 128, 159, 160, 191, 222, 253):
        e = 254 - sh
        g6.append(bf16_word(0, e, 127))
        g6.append(bf16_word(1, e, 127))
    groups.append(g6)

    # g7, g8: digit_pair saturation at -136 (s8 = -128) and +119 (s8 = +127).
    groups.append([bf16_word(0, 127, 0)] + [bf16_word(1, 105, 8)] * 31)
    groups.append([bf16_word(0, 127, 0)] + [bf16_word(0, 104, 110)] * 31)

    # g9..g11: emax = 155, 156, 157 (odd/even split exponent ea/eb around 156).
    for em in (155, 156, 157):
        grp = [
            bf16_word(0, em, 0),       bf16_word(1, em, 127),
            bf16_word(0, em - 22, 9),  bf16_word(1, em - 22, 9),
            bf16_word(0, em - 23, 1),  bf16_word(1, em - 23, 1),
            bf16_word(0, em - 30, 0),  bf16_word(1, em - 30, 127),
            bf16_word(0, em - 31, 127), bf16_word(1, em - 31, 127),
            0x0000, 0x8000, 0x0001, 0x807F,
        ] + [bf16_word(c & 1, em - (c % 33), (31 * c + 13) & 0x7F) for c in range(18)]
        groups.append(grp)

    # g12: all -0.0 (0x8000).
    groups.append([0x8000] * 32)

    # g13..g15: +Inf (0x7F80), -Inf (0xFF80), signaling +NaN (0x7F81) and negative -NaN (0xFFFF).
    g13 = [bf16_word(c & 1, 120 + (c % 10), (7 * c) & 0x7F) for c in range(32)]
    g13[13] = 0x7F80
    groups.append(g13)

    g14 = [bf16_word(c & 1, 60 + (c % 10), (9 * c) & 0x7F) for c in range(32)]
    g14[29] = 0xFF80
    groups.append(g14)

    g15 = [bf16_word(c & 1, 1 + (c % 10), (13 * c) & 0x7F) for c in range(32)]
    g15[4] = 0x7F81
    g15[21] = 0xFFFF
    groups.append(g15)

    require(len(groups) == 16 and all(len(g) == 32 for g in groups), "malformed edge_groups")
    return b"".join(U16.pack(w) for g in groups for w in g)


def pow2_fraction(exp):
    return fractions.Fraction(1 << exp, 1) if exp >= 0 else fractions.Fraction(1, 1 << (-exp))


def rational_xi(word, emax, mode="clean"):
    """Independent exact-rational fixed-point scaling x * 2^(156 - emax) without << 22 bit tricks."""
    sign = -1 if (word & 0x8000) else 1
    e = (word >> 7) & 0xFF
    frac = word & 0x7F
    if e == 0:
        abs_x = fractions.Fraction(frac, 1 << 133)
        e_eff = 1
    else:
        abs_x = fractions.Fraction(128 + frac, 128) * pow2_fraction(e - 127)
        e_eff = e
    q = abs_x * pow2_fraction(156 - emax)
    sh = emax - e_eff
    if mode == "clean":
        # Pure rational round-half-away-from-zero: floor(|q| + 1/2). Automatically 0 for all sh >= 31.
        mag = (2 * q.numerator + q.denominator) // (2 * q.denominator)
    elif mode == "trunc_shift":
        mag = 0 if sh >= 31 else (q.numerator // q.denominator)
    elif mode == "rne_tie":
        whole = q.numerator // q.denominator
        rem = q - whole
        half = fractions.Fraction(1, 2)
        mag = whole + (1 if (rem > half or (rem == half and (whole & 1))) else 0)
    elif mode == "shift30_zero":
        mag = 0 if sh >= 30 else ((2 * q.numerator + q.denominator) // (2 * q.denominator))
    else:
        raise ValueError(f"unknown mode {mode}")
    return sign * mag, sign * abs_x, sh


def balanced_radix16(xi):
    """Independent centered Euclidean division into 8 balanced base-16 digits in [-8, 7] (no 0x88888888 XOR)."""
    require(-(1 << 30) < xi < (1 << 30), f"xi out of 30-bit fixed-point bound: {xi}")
    rem = xi
    digits = []
    for _ in range(8):
        d = rem % 16
        if d >= 8:
            d -= 16
        digits.append(d)
        rem = (rem - d) // 16
    require(rem == 0, f"non-zero remainder after 8 balanced digits for xi={xi}")
    require(sum(digits[j] * (16 ** j) for j in range(8)) == xi, "balanced digit reconstruction failed")
    u = 0
    for j, d in enumerate(digits):
        u |= (d & 0xF) << (4 * j)
    pairs = [digits[2 * t] + 16 * digits[2 * t + 1] for t in range(4)]
    require(all(-136 <= p <= 119 for p in pairs), "digit_pair outside [-136, 119]")
    require(sum(pairs[t] * (256 ** t) for t in range(4)) == xi, "digit_pair reconstruction failed")
    return u, pairs


def stage_oracle(x_bytes, mode="clean"):
    """Compute exact expected bst || sd || fe || pairs bytes for an input row."""
    words = [w[0] for w in U16.iter_unpack(x_bytes)]
    require(len(words) % 32 == 0, "row column count must be a multiple of 32")
    groups = len(words) // 32
    bst = [0] * (groups * 64)
    sd = [0] * (groups * 4)
    fe = [0] * (groups * 2)
    pairs_flat = [0] * (len(words) * 4)

    for g in range(groups):
        grp = words[g * 32 : (g + 1) * 32]
        mx = max(w & 0x7FFF for w in grp)
        emax = max(mx >> 7, 1)
        step = pow2_fraction(emax - 156)
        u_grp = []
        p_grp = []
        for c, w in enumerate(grp):
            xi, exact_val, sh = rational_xi(w, emax, mode)
            if mode == "clean" and (mx >> 7) < 255:
                err = abs(xi * step - exact_val)
                require(err <= step / 2, f"group {g} col {c}: error {err} exceeds 0.5 ULP ({step / 2})")
                if sh <= 22:
                    require(err == 0, f"group {g} col {c}: sh={sh} <= 22 must be exact")
            u, pairs = balanced_radix16(xi)
            u_grp.append(u)
            p_grp.append(pairs)
            base_idx = (g * 32 + c) * 4
            for t in range(4):
                pairs_flat[base_idx + t] = pairs[t]

        for half in range(2):
            s_step = 2 * g + half
            sub = u_grp[half * 16 : (half + 1) * 16]
            for tt in range(4):
                u0, u1 = sub[2 * tt], sub[2 * tt + 1]
                u2, u3 = sub[8 + 2 * tt], sub[8 + 2 * tt + 1]
                for d in range(8):
                    shift = 4 * d
                    word32 = (
                        ((u0 >> shift) & 0xF)
                        | (((u1 >> shift) & 0xF) << 4)
                        | (((u2 >> shift) & 0xF) << 16)
                        | (((u3 >> shift) & 0xF) << 20)
                    )
                    require((word32 & 0xFF00FF00) == 0, "non-zero k-slots 2,3,6,7 in bst")
                    bst[s_step * 32 + 4 * d + tt] = word32

        for t in range(4):
            total_pair = sum(p_grp[c][t] for c in range(32))
            require(-4352 <= total_pair <= 3808, "group digit_pair sum out of biased i16 range")
            sd[g * 4 + t] = total_pair

        exp_diff = emax - 156
        ea = int(exp_diff / 2)  # C++ signed integer division truncates toward zero
        eb = exp_diff - ea
        if (mx >> 7) == 255:
            fe[g * 2] = 0x7FC00000
            fe[g * 2 + 1] = (127 + eb) << 23
        else:
            require(1 <= 127 + ea <= 254 and 1 <= 127 + eb <= 254, "split exponent factor not normal FP32")
            fe[g * 2] = (127 + ea) << 23
            fe[g * 2 + 1] = (127 + eb) << 23
            require(pow2_fraction(ea) * pow2_fraction(eb) == step, "split exponent product mismatch")

    return (
        b"".join(U32.pack(w) for w in bst)
        + b"".join(I32.pack(v) for v in sd)
        + b"".join(U32.pack(w) for w in fe)
        + b"".join(I16.pack(v) for v in pairs_flat)
    )


def build_oracle():
    linear_rows = build_linear_rs_rows()
    linear_clean = {}
    for name, x_bytes in linear_rows:
        require(sha256(x_bytes) == FROZEN_LINEAR_INPUT_SHA256[name], f"input digest mismatch for {name}")
        clean = stage_oracle(x_bytes, "clean")
        require(sha256(clean) == FROZEN_LINEAR_CLEAN_SHA256[name], f"clean oracle digest mismatch for {name}")
        linear_clean[name] = clean

    edge_in = build_edge_groups()
    require(sha256(edge_in) == FROZEN_EDGE_INPUT_SHA256, "edge_groups input digest mismatch")
    edge_clean = stage_oracle(edge_in, "clean")
    require(sha256(edge_clean) == FROZEN_EDGE_CLEAN_SHA256, "edge_groups clean digest mismatch")

    multi_in = edge_in * 8
    require(sha256(multi_in) == FROZEN_MULTI_INPUT_SHA256, "multi_iter_4096 input digest mismatch")
    multi_clean = stage_oracle(multi_in, "clean")
    require(sha256(multi_clean) == FROZEN_MULTI_CLEAN_SHA256, "multi_iter_4096 clean digest mismatch")

    wide_in = dict(linear_rows)["45_binades"]
    fault_expected = {
        "45_binades_trunc_shift": (linear_clean["45_binades"], stage_oracle(wide_in, "trunc_shift")),
        "edge_trunc_shift": (edge_clean, stage_oracle(edge_in, "trunc_shift")),
        "edge_rne_tie": (edge_clean, stage_oracle(edge_in, "rne_tie")),
        "edge_shift30_zero": (edge_clean, stage_oracle(edge_in, "shift30_zero")),
    }
    for key, (clean_ref, mut_ref) in fault_expected.items():
        spec = FROZEN_FAULTS[key]
        diffs = [i for i in range(len(clean_ref)) if clean_ref[i] != mut_ref[i]]
        require(
            sha256(mut_ref) == spec["sha256"]
            and len(diffs) == spec["diff_bytes"]
            and diffs[0] == spec["first_byte"]
            and clean_ref[diffs[0]] == spec["want_byte"]
            and mut_ref[diffs[0]] == spec["got_byte"],
            f"predeclared fault {key} signature drifted",
        )

    return linear_rows, linear_clean, edge_in, edge_clean, multi_in, multi_clean, fault_expected


def verify_consumer_checkout(sparkplug_root):
    head = subprocess.check_output(
        ["git", "-C", str(sparkplug_root), "rev-parse", "HEAD"], text=True, timeout=10
    ).strip()
    tree = subprocess.check_output(
        ["git", "-C", str(sparkplug_root), "rev-parse", "HEAD^{tree}"], text=True, timeout=10
    ).strip()
    require(head == CONSUMER_PIN, f"expected consumer HEAD {CONSUMER_PIN}, got {head}")
    require(tree == CONSUMER_TREE, f"expected consumer tree {CONSUMER_TREE}, got {tree}")
    for rel, want_sha in CONSUMER_SHA256.items():
        data = (sparkplug_root / rel).read_bytes()
        require(sha256(data) == want_sha, f"consumer SHA-256 mismatch for {rel}")
        if rel == LINEAR_RS_PATH:
            require(git_blob_sha1(data) == LINEAR_RS_BLOB, "tests/linear.rs blob mismatch")
        if rel == K03_CUH_PATH:
            require(git_blob_sha1(data) == K03_CUH_BLOB, "k03_linear.cuh blob mismatch")

    cuh_lines = (sparkplug_root / K03_CUH_PATH).read_text(encoding="utf-8").splitlines(keepends=True)
    want_verbatim = "".join(cuh_lines[187:201])
    stage_text = STAGE_CPP.read_text(encoding="utf-8")
    start = stage_text.index(VERBATIM_BEGIN) + len(VERBATIM_BEGIN)
    end = stage_text.index(VERBATIM_END, start)
    require(
        stage_text[start:end] == want_verbatim,
        "stage.cpp fixed_digits / digit_pair body differs from k03_linear.cuh lines 188-201",
    )
    print(
        f"verified read-only consumer pin {CONSUMER_PIN[:12]}, linear.rs blob {LINEAR_RS_BLOB[:12]} "
        f"and verbatim k03_linear.cuh lines 188-201"
    )


def read_frame(stream, label, fill, payload_len):
    total = 2 * OUTER_GUARD + payload_len
    frame = stream.read(total)
    require(len(frame) == total, f"{label}: truncated frame ({len(frame)} != {total})")
    want_guard = bytes([fill]) * OUTER_GUARD
    require(frame[:OUTER_GUARD] == want_guard, f"{label}: leading 128-byte guard corrupted")
    require(frame[-OUTER_GUARD:] == want_guard, f"{label}: trailing 128-byte guard corrupted")
    return frame, frame[OUTER_GUARD : OUTER_GUARD + payload_len]


def first_mismatch(got, want):
    if len(got) != len(want):
        return ("length", len(got), len(want))
    for idx, (a, b) in enumerate(zip(got, want)):
        if a != b:
            return ("byte", idx, b, a)
    return None


def expect_equal(label, got, want):
    diff = first_mismatch(got, want)
    if diff is not None:
        raise ValueError(f"{label}: mismatch {diff}")


def self_falsify_capture(raw_frame, want_payload, fill):
    """Mutate a private copy of a captured frame across guards, bst, sd, fe and pairs."""
    altered = bytearray(raw_frame)
    want_guard = bytes([fill]) * OUTER_GUARD
    for guard_pos in (0, OUTER_GUARD - 1, len(altered) - OUTER_GUARD, len(altered) - 1):
        orig = altered[guard_pos]
        altered[guard_pos] = orig ^ 0x01
        bad_guard = (
            altered[:OUTER_GUARD] != want_guard or altered[-OUTER_GUARD:] != want_guard
        )
        require(bad_guard, f"comparator missed guard corruption at {guard_pos}")
        altered[guard_pos] = orig

    groups = len(want_payload) // 536
    bst_off = 0
    sd_off = groups * 256
    fe_off = sd_off + groups * 16
    pairs_off = fe_off + groups * 8
    for rel in (bst_off, sd_off, fe_off, pairs_off, len(want_payload) - 1):
        pos = OUTER_GUARD + rel
        orig = altered[pos]
        altered[pos] = orig ^ 0x01
        got_slice = bytes(altered[OUTER_GUARD : OUTER_GUARD + len(want_payload)])
        require(
            first_mismatch(got_slice, want_payload) == ("byte", rel, orig, orig ^ 0x01),
            f"comparator missed payload byte flip at {rel}",
        )
        altered[pos] = orig


def main(argv):
    require(sys.byteorder == "little", "requires a little-endian host")
    if len(argv) > 2:
        raise SystemExit("usage: python3 -IB tests/fixed_digits/check.py [SPARKPLUG_ROOT]")
    if len(argv) == 2:
        verify_consumer_checkout(Path(argv[1]).resolve(strict=True))

    (
        linear_rows,
        linear_clean,
        edge_in,
        edge_clean,
        multi_in,
        multi_clean,
        fault_expected,
    ) = build_oracle()

    stdin_chunks = [LEFT_IN_GUARD + b + RIGHT_IN_GUARD for _, b in linear_rows]
    stdin_chunks.append(LEFT_IN_GUARD + edge_in + RIGHT_IN_GUARD)
    stdin_chunks.append(LEFT_IN_GUARD + multi_in + RIGHT_IN_GUARD)
    stdin_payload = b"".join(stdin_chunks)

    cxx = os.environ.get("CXX", "g++")
    with tempfile.TemporaryDirectory(prefix="fixed-digits-") as tmp_str:
        tmp = Path(tmp_str)
        binary = tmp / "fixed_digits_stage"
        subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fno-strict-aliasing",
                "-U_FORTIFY_SOURCE",
                "-fno-extern-tls-init",
                "-ffp-contract=off",
                "-Iemu",
                "-Iemu/include",
                "emu/api.cpp",
                "emu/cuda_emu.cpp",
                "tests/fixed_digits/stage.cpp",
                "-o",
                str(binary),
            ],
            cwd=ROOT,
            check=True,
            timeout=60,
        )

        with tempfile.TemporaryFile(dir=tmp) as out_stream:
            subprocess.run([str(binary)], input=stdin_payload, stdout=out_stream, check=True, timeout=60)
            out_stream.seek(0)

            # 1. All 8 linear.rs rows (G = 48, K = 1536).
            for idx, (name, _) in enumerate(linear_rows):
                want = linear_clean[name]
                raw_a5, got_a5 = read_frame(out_stream, f"linear.{name} fill=0xa5", 0xA5, len(want))
                expect_equal(f"linear.{name} fill=0xa5", got_a5, want)
                if idx in (0, 3):
                    _, got_5a = read_frame(out_stream, f"linear.{name} fill=0x5a", 0x5A, len(want))
                    expect_equal(f"linear.{name} fill=0x5a", got_5a, want)
                    self_falsify_capture(raw_a5, want, 0xA5)
                    fills = "0xa5,0x5a"
                else:
                    fills = "0xa5"
                print(f"PASS linear::{name} groups=48 fills={fills} sha256={FROZEN_LINEAR_CLEAN_SHA256[name]}")

            # 2. Synthetic 16-group boundary row and 128-group multi-iteration row.
            raw_edge, got_edge_a5 = read_frame(out_stream, "edge_groups fill=0xa5", 0xA5, len(edge_clean))
            _, got_edge_5a = read_frame(out_stream, "edge_groups fill=0x5a", 0x5A, len(edge_clean))
            expect_equal("edge_groups fill=0xa5", got_edge_a5, edge_clean)
            expect_equal("edge_groups fill=0x5a", got_edge_5a, edge_clean)
            self_falsify_capture(raw_edge, edge_clean, 0xA5)
            print(f"PASS edge_groups groups=16 fills=0xa5,0x5a sha256={FROZEN_EDGE_CLEAN_SHA256}")

            _, got_multi = read_frame(out_stream, "multi_iter_4096 fill=0xa5", 0xA5, len(multi_clean))
            expect_equal("multi_iter_4096 fill=0xa5", got_multi, multi_clean)
            print(f"PASS multi_iter_4096 groups=128 fills=0xa5 sha256={FROZEN_MULTI_CLEAN_SHA256}")

            # 3. Predeclared wrong-rounding negative controls.
            for key in ("45_binades_trunc_shift", "edge_trunc_shift", "edge_rne_tie", "edge_shift30_zero"):
                clean_ref, mut_ref = fault_expected[key]
                spec = FROZEN_FAULTS[key]
                _, got_mut = read_frame(out_stream, f"fault.{key}", 0xA5, len(mut_ref))
                diffs = [i for i in range(len(clean_ref)) if clean_ref[i] != got_mut[i]]
                require(
                    len(diffs) == spec["diff_bytes"]
                    and diffs[0] == spec["first_byte"]
                    and clean_ref[diffs[0]] == spec["want_byte"]
                    and got_mut[diffs[0]] == spec["got_byte"],
                    f"fault.{key}: unexpected mismatch signature",
                )
                expect_equal(f"fault.{key} exact mutant payload", got_mut, mut_ref)
                print(
                    f"REJECTED {key} bytes_diff={spec['diff_bytes']} first_byte={spec['first_byte']} "
                    f"({spec['section']} want=0x{spec['want_byte']:02x} got=0x{spec['got_byte']:02x}) "
                    f"sha256={spec['sha256']}"
                )

            require(out_stream.read(1) == b"", "unexpected extra trailing bytes on stdout")

    print("fixed_digits: 8 linear.rs rows, 16 edge groups, 128-group loop, guards and 4 rounding controls passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
