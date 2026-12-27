#!/usr/bin/env python3
"""Run Sparkplug's K13 Q2 head screen + exact INT4 rescore on the CPU emulator for the
zero-activation row tie/overflow subset of
`head_screen::ties_flat_rows_and_wide_margins_take_the_exact_order`.

  head_zero_ties.py SPARKPLUG_ROOT [--falsify]
  head_zero_ties.py --check-oracle [SPARKPLUG_ROOT]

Included subset:
  - Case 0 (`zero_row_overflow`): exact geometry and launch parameters of
    `Case { acts: Acts::ZeroRow, ..Case::new(16_384, 512, 2, 512, 10.0, 8) }` from
    `crates/sparkplug-cuda/tests/head_screen.rs` (blob 1bfc53ccd850390e3941c3c0d79db40aec1c5aac):
    V = 16,384 (1,024 tiles, 18 screen blocks with partial tail block 17), D = 512, rows = 2,
    cap = 512, margin = 10.0, min_rank = 16, ops = SPK_HEAD_SCREEN | SPK_HEAD_RESCORE.
    Row 0 activations are all +0.0f (every approx logit is +/-0.0f, all 16,384 tie, total > kTMax
    triggers the exact slow path, lowest 512 IDs [0..511] selected, SPK_CTL_SCREEN_OVERFLOW set).
    Row 1 has non-zero BF16 activations with 500 strictly-above winners plus a 32-way exact tie
    crossing the rank 511/512 boundary (12 lowest tied IDs kept, 20 excluded).
  - Case 1 (`flag_clear_and_tail_control`): non-overflowing control (V = 512, D = 512, rows = 2,
    cap = 512, margin = 0.0, min_rank = 16) starting with stale SPK_CTL_SCREEN_OVERFLOW = 1 and
    stale cand_count = [7; 8]. Row 0 is all +0.0f with exact n_s == cap (512 == 512, no overflow);
    Row 1 keeps 16 candidates (< cap) so slots 16..511 in cand_ids and cand_logits must stay
    untouched at the run's fill byte (0xEE / 0x11), and flags_out must be cleared to 0.
  - Eight malformed-argument refusal controls against spk_head_q2_screen.

Excluded cases (NOT covered by this fixture):
  - Case { pairs: true, ..Case::new(16_384, 512, 3, 512, 0.5, 7) }
  - Case::new(65_536, 512, 3, 300, 10.0, 9)
  - Case { min_rank: 0, ..Case::new(16_384, 512, 3, 512, 0.5, 10) }
  - Case { min_rank: 100, ..Case::new(16_384, 512, 3, 512, 0.5, 11) }
  - Case { full: true, ..Case::new(8192, 512, 3, 512, 1.0, 12) }
  - Case { full: true, ..Case::new(8192, 1024, 7, 512, 1.0, 13) }
  - full_head() K03 full-head comparison (SPK_HEAD_FULL / k03_linear.cu) and sparkplug-format
    int4::quantize + build_q2 weight generation (deterministic synthetic Q2/INT4 tensors of exact
    shape are used instead).
  - k_head_screen_rows (rows > 4), k_rescore_mma, multi-entry batching, SPK_HEAD_ARGMAX,
    a_nan_activation_row_is_a_numeric_fault, CudaBackend, physical GPU parity, and timing.
"""
import hashlib
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent.parent
ROOT = TESTS_DIR.parent
sys.path.insert(0, str(TESTS_DIR))
from frozen_byte_compare import INVALID_CASE, MATCH, MISMATCH, compare  # noqa: E402

KERNEL = "crates/sparkplug-cuda/kernels/k13_screen.cu"
RESCORE_HEADER = "crates/sparkplug-cuda/kernels/head_rescore.cuh"

# Pinned Sparkplug source SHA-256s at eff3b1e192c37b7dc3b488ab34ab483c58a8927a.
SOURCES = {
    KERNEL: "17bb93ca61ec2149691b82428ebf91e4ec80dd18158c68dd36ae19ddefb737d5",
    RESCORE_HEADER: "c7734fb571a7f860e1984fc52021c4c5bd82007042eb685a48cb142ed877dd95",
    "crates/sparkplug-cuda/kernels/k13_head.cu": "d6021ed55c42f3321c19192053510aa88009645278ea68eb01e00abe48ffcdb5",
    "crates/sparkplug-cuda/kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    "crates/sparkplug-cuda/kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    "crates/sparkplug-cuda/include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    "crates/sparkplug-cuda/include/sparkplug_m2.h": "8c915a54c484ee54d3d300a554426ccceb38d25b698c5c1a05e677eaa18e1f37",
    "crates/sparkplug-cuda/shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
    "crates/sparkplug-cuda/tests/head_screen.rs": "6224c8d95ecd7d50fd9c2aa20ec5738e0e57bae437da587f4d9564ffc8633ce9",
    "crates/sparkplug-core/src/reference/k13.rs": "4ff1715b0f128e80911b8adb5351d049c996d074beddd22c985b8d000071881e",
    "crates/sparkplug-core/src/reference/common.rs": "084357417a9191505e55abdfbfab1d2f03b1a2e5874ab3633267af11b331b328",
    "crates/sparkplug-core/src/layouts.rs": "c21d8f499a902f9ad15c0f77db5134dfc5bc51009ea89429da733742dbd07f87",
    "crates/sparkplug-core/src/numerics.rs": "ea9d2de896e747b8790d1320f75f32ddd11684e8a0cade072dc69a148af9f253",
    "crates/sparkplug-cuda/src/levers/l1_draft_screen.rs": "1ba7b0726e5b31be64581064c23865f36089b72b78b66bde3cab798432694291",
    "crates/sparkplug-format/src/fixture.rs": "9c1298cdaefb3c5fa326524f50465baff280671312709b25c3398e5105150637",
    "crates/sparkplug-format/src/formats/int4.rs": "6f5274423eae55454687a7b98591830ac48fd857c0e179f395c1f13388212adc",
}

HEAD_SCREEN_RS_BLOB_SHA1 = "1bfc53ccd850390e3941c3c0d79db40aec1c5aac"

# Exact mechanical chevron lowerings applied ONLY to ephemeral temp copy of head_rescore.cuh.
RESCORE_CHEVRON_LOWERINGS = (
    (
        "    k_rescore_u4<<<grid, 32u * (rp.ks > 4u ? rp.ks : 4u), 0, spk_stream(rt)>>>(rp);",
        "    spk_launch(rt, k_rescore_u4, grid, 32u * (rp.ks > 4u ? rp.ks : 4u), 0, rp);",
    ),
    (
        "  k_rescore_mma<<<grid, 32u * (ks > 4u ? ks : 4u), 0, spk_stream(rt)>>>(rp);",
        "  spk_launch(rt, k_rescore_mma, grid, 32u * (ks > 4u ? ks : 4u), 0, rp);",
    ),
)

GUARD = 512
FILLS = (0xEE, 0x11)
CTL_BYTES = 512
SPK_CTL_SCREEN_OVERFLOW = 1

# Guard bitmask positions: 0..7 = pre/post of (approx, cand_ids, cand_logits, ctl), 8 = scratch_guard.
GUARD_APPROX_PRE = 1 << 0
GUARD_APPROX_POST = 1 << 1
GUARD_IDS_PRE = 1 << 2
GUARD_IDS_POST = 1 << 3
GUARD_LOGITS_PRE = 1 << 4
GUARD_LOGITS_POST = 1 << 5
GUARD_CTL_PRE = 1 << 6
GUARD_CTL_POST = 1 << 7
GUARD_SCRATCH = 1 << 8

# Exact CMakeLists.txt flags required by the standalone emulator.
FLAGS = [
    "-std=c++17",
    "-O2",
    "-Wall",
    "-Wextra",
    "-fno-strict-aliasing",
    "-U_FORTIFY_SOURCE",
    "-fno-extern-tls-init",
    "-ffp-contract=off",
]

# Frozen independent oracle SHA-256 digests (computed from pure-Python reference + exact u4 model).
FROZEN = {
    "inputs": "5afb414bbdff420ba5232dac18d64b072846fd4340ab878819b79f1722ac62bc",
    "case0_approx": "591c757c447c95ada12f4be05b5040a3c506adf25686ed121d4f65489461e687",
    "case0_cand_ids": "4c2104bd3ee73c6720e9278d2174a15c3a293754b66584d45c5c79366819a02f",
    "case0_cand_logits": "b9dbc095cfda856f37222d4cc34d6c1bd2f7f9612fdbad1fea02d49d73c0a360",
    "case0_ctl": "5ab15d4af920f1fb3b556fa76e1056020e30cfc1e316b2b932adfff4530c9970",
    "case1_approx": "4815e5aa954dc859dd8ab2085cd4a05fd71e0a4fd64f5c8a6e2b90f25012e32c",
    "case1_cand_ids": "69f0d4e5b4a3fe418033ece59779271232dc240a96a7ad11160abbfdbe456501",
    "case1_cand_logits": "0b95cd70b101c4e3cd205533ebba95343727618169c5fd60cce88e3b13505cab",
    "case1_ctl": "a194d77b3e8029036c4e0b4fd7d5e47a4815562e2adfb152904b6c0225561f3a",
}

# ---- Exact IEEE-754 / Sparkplug scalar helpers -------------------------------------------------

_PACK_F = struct.Struct("<f").pack
_UNPACK_F = struct.Struct("<f").unpack
_PACK_I = struct.Struct("<I").pack
_UNPACK_I = struct.Struct("<I").unpack
_PACK_D = struct.Struct("<d").pack
_UNPACK_D = struct.Struct("<d").unpack
_PACK_Q = struct.Struct("<Q").pack
_UNPACK_Q = struct.Struct("<Q").unpack

K_NAN_F32 = 0x7FFFFFFF


def f32_bits(x: float) -> int:
    return _UNPACK_I(_PACK_F(x))[0]


def bits_f32(u: int) -> float:
    return _UNPACK_F(_PACK_I(u & 0xFFFFFFFF))[0]


def f32_canon(x: float) -> float:
    return bits_f32(K_NAN_F32) if math.isnan(x) else bits_f32(f32_bits(x))


def mul_rn(a: float, b: float) -> float:
    return f32_canon(a * b)


def add_rn(a: float, b: float) -> float:
    return f32_canon(a + b)


def fma_rn(a: float, b: float, c: float) -> float:
    """Exact bit-for-bit model of emu::fma_rn (emu/arith.h): round-to-odd in FP64, then RNE to FP32."""
    p = a * b
    s = p + c
    if s - s == 0.0:
        t = s - p
        lost = (p - (s - t)) + (c - t)
        if lost != 0.0:
            sb = _UNPACK_Q(_PACK_D(s))[0]
            if (sb & 1) == 0:
                delta = 1 if ((lost > 0.0) == (s > 0.0)) else -1
                s = _UNPACK_D(_PACK_Q(sb + delta))[0]
    return f32_canon(s)


def bf16_to_f32(bits: int) -> float:
    return bits_f32((bits & 0xFFFF) << 16)


def f32_to_bf16(x: float) -> int:
    b = f32_bits(x)
    if (b & 0x7FFFFFFF) > 0x7F800000:
        return ((b >> 16) | 0x0040) & 0xFFFF
    lsb = (b >> 16) & 1
    return ((b + 0x7FFF + lsb) >> 16) & 0xFFFF


def f16_to_f32(h: int) -> float:
    sign = (h & 0x8000) << 16
    e = (h >> 10) & 31
    m = h & 1023
    if e == 31:
        return bits_f32(K_NAN_F32 if m else (sign | 0x7F800000))
    if e == 0:
        return bits_f32(sign | f32_bits(float(m) * (2.0 ** -24)))
    return bits_f32(sign | ((e + 112) << 23) | (m << 13))


def f32_to_f16(v: float) -> int:
    u = f32_bits(v)
    sign = (u >> 16) & 0x8000
    a = u & 0x7FFFFFFF
    if a > 0x7F800000:
        return 0x7FFF
    if a >= 0x477FF000:
        return sign | 0x7C00
    e = a >> 23
    if e < 113:
        e = 113
    steps = int(round(bits_f32(a) * bits_f32((264 - e) << 23)))
    return (sign | (((e - 113) << 10) + steps)) & 0xFFFF


def order_key(a: float) -> int:
    u = f32_bits(a)
    if (u & 0x7FFFFFFF) == 0:
        u = 0
    return (~u & 0xFFFFFFFF) if (u & 0x80000000) else (u | 0x80000000)


class Rng:
    """Exact SplitMix64 generator from crates/sparkplug-format/src/fixture.rs."""

    def __init__(self, seed: int):
        self.state = (seed ^ 0x5EED5EED5EED5EED) & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def uniform(self) -> float:
        return f32_canon(float(self.next_u64() >> 40) / float(1 << 24))

    def normal(self) -> float:
        s = add_rn(add_rn(add_rn(self.uniform(), self.uniform()), self.uniform()), self.uniform())
        return mul_rn(add_rn(s, -2.0), bits_f32(f32_bits(1.7320508)))


# ---- Q2 and INT4G32_T16 layout encoders + independent decoders ---------------------------------

# Precompute q2_pos(w, slot) -> (row, col) matching crates/sparkplug-core/src/layouts.rs.
_Q2_POS = [
    [
        ((w % 32) // 4 + ((s // 2) % 2) * 8, (w // 32) * 32 + (s // 4) * 8 + ((w % 32) % 4) * 2 + (s % 2))
        for s in range(8)
    ]
    for w in range(64)
]

# Precompute (row, col_in_32) -> (subtile_s, lane_l, elem_e) for INT4G32_T16.
_INT4_POS = {}
for _s in range(2):
    for _l in range(32):
        for _e in range(8):
            _r = _l // 4 + 8 * ((_e // 2) % 2)
            _c = 16 * _s + 2 * (_l % 4) + (_e % 2) + 8 * (_e // 4)
            _INT4_POS[(_r, _c)] = (_s, _l, _e)


def q2_decoded_row(row_codes: list, row_params: list) -> list:
    """Decode one head row's Q2 weights [512] using exact FP16/FP32 reference arithmetic."""
    out = []
    for g in range(8):
        step_bits, off_bits = row_params[g]
        step = f16_to_f32(step_bits)
        off = f16_to_f32(off_bits)
        lut = [f16_to_f32(f32_to_f16(add_rn(mul_rn(float(q), step), off))) for q in range(4)]
        base = g * 64
        for c in range(64):
            out.append(lut[row_codes[base + c]])
    return out


def pack_q2_tile(tile_codes_16x512: list, tile_params_16x8: list) -> tuple:
    """Pack 16 rows x 512 cols into (codes_bytes=2048, params_bytes=512)."""
    c_words = []
    p_bytes = bytearray(8 * 16 * 4)
    for g in range(8):
        for r in range(16):
            step_bits, off_bits = tile_params_16x8[r][g]
            po = (g * 16 + r) * 4
            struct.pack_into("<HH", p_bytes, po, step_bits, off_bits)
        base = g * 64
        for w in range(64):
            word = 0
            pos_w = _Q2_POS[w]
            for s in range(8):
                r, c = pos_w[s]
                row_c = tile_codes_16x512[r]
                word |= (row_c[base + c] << (2 * s)) | (row_c[base + c + 16] << (2 * s + 16))
            c_words.append(word)
    return struct.pack(f"<{len(c_words)}I", *c_words), bytes(p_bytes)


def pack_int4_tile(tile_codes_16x512: list, tile_scales_16x16: list, tile_zps_16x16: list) -> bytes:
    """Pack one INT4G32_T16 tile (16 rows x 512 cols = 4,736 bytes; 16*296 = 4,736)."""
    groups = 16
    stride = ((groups * 296 + 127) // 128) * 128
    assert stride == 4736
    buf = bytearray(stride)
    words = [0] * (groups * 64)
    for g in range(groups):
        c0 = g * 32
        for r in range(16):
            rc = tile_codes_16x512[r]
            for c in range(32):
                s, l, e = _INT4_POS[(r, c)]
                words[(2 * g + s) * 32 + l] |= (rc[c0 + c] & 0xF) << (4 * e)
        zpw = 0
        for r in range(16):
            struct.pack_into("<H", buf, groups * 256 + (g * 16 + r) * 2, tile_scales_16x16[r][g])
            zpw |= (tile_zps_16x16[r][g] & 0xF) << (4 * r)
        struct.pack_into("<Q", buf, groups * 288 + g * 8, zpw)
    struct.pack_into(f"<{len(words)}I", buf, 0, *words)
    return bytes(buf)


def decode_int4_row_from_tile(tile_bytes: bytes, row_in_tile: int, d: int) -> tuple:
    """Independently decode one row of an INT4G32_T16 tile into (codes[d], zps[G], scales_bf16[G])."""
    groups = d // 32
    codes = [0] * d
    zps = [0] * groups
    scales = [0] * groups
    for g in range(groups):
        scales[g] = struct.unpack_from("<H", tile_bytes, groups * 256 + (g * 16 + row_in_tile) * 2)[0]
        zpw = struct.unpack_from("<Q", tile_bytes, groups * 288 + g * 8)[0]
        zps[g] = (zpw >> (4 * row_in_tile)) & 0xF
        for c in range(32):
            s, l, e = _INT4_POS[(row_in_tile, c)]
            word = struct.unpack_from("<I", tile_bytes, ((2 * g + s) * 32 + l) * 4)[0]
            codes[g * 32 + c] = (word >> (4 * e)) & 0xF
    return codes, zps, scales


# ---- Independent scalar reference + exact k_rescore_u4 arithmetic ------------------------------

def s32(u: int) -> int:
    u &= 0xFFFFFFFF
    return u - 0x100000000 if (u & 0x80000000) else u


def c_div_trunc(num: int, den: int) -> int:
    """C++ integer division truncating toward zero."""
    q = abs(num) // abs(den)
    return -q if (num < 0) ^ (den < 0) else q


def fixed_digits(bf16: int, emax: int) -> int:
    a = bf16 & 0x7FFF
    e = a >> 7
    m = (a & 0x7F) | (0x80 if e else 0)
    sh = emax - (e if e else 1)
    v = (m << 22) & 0xFFFFFFFF
    if sh >= 31:
        v = 0
    elif sh > 0:
        v = (((v >> (sh - 1)) + 1) >> 1) & 0xFFFFFFFF
    xi = (-v if (bf16 & 0x8000) else v) & 0xFFFFFFFF
    return ((xi + 0x88888888) & 0xFFFFFFFF) ^ 0x88888888


def digit4(u: int, j: int) -> int:
    return s32((u << (28 - 4 * j)) & 0xFFFFFFFF) >> 28


def stage_u4_row(x_bf16: list) -> tuple:
    """Stage pd[d][4] and fe[G][2] exactly as head_rescore.cuh::k_rescore_u4 does."""
    d = len(x_bf16)
    groups = d // 32
    pd = [[0, 0, 0, 0] for _ in range(d)]
    fe = [(0.0, 0.0)] * groups
    for g in range(groups):
        mx = 0
        base = g * 32
        for c in range(32):
            mx = max(mx, x_bf16[base + c] & 0x7FFF)
        emax = max(mx >> 7, 1)
        for c in range(32):
            u = fixed_digits(x_bf16[base + c], emax)
            pd[base + c] = [
                digit4(u, 0) + 16 * digit4(u, 1),
                digit4(u, 2) + 16 * digit4(u, 3),
                digit4(u, 4) + 16 * digit4(u, 5),
                digit4(u, 6) + 16 * digit4(u, 7),
            ]
        ea = c_div_trunc(emax - 156, 2)
        eb = (emax - 156) - ea
        fe0 = bits_f32(0x7FC00000) if (mx >> 7) == 255 else bits_f32(((127 + ea) << 23) & 0xFFFFFFFF)
        fe1 = bits_f32(((127 + eb) << 23) & 0xFFFFFFFF)
        fe[g] = (fe0, fe1)
    return pd, fe


def u4_ks_for_shape(v: int, d: int) -> int:
    tiles = v // 16
    groups32 = d // 32
    ks = 1
    for c in (12, 8, 6, 4, 3, 2):
        if c * 4 <= groups32 and tiles * c <= 96 * 24:
            ks = c
            break
    return ks


def rescore_u4_row(codes: list, zps: list, scales_bf16: list, pd: list, fe: list, ks: int) -> float:
    """Bit-exact model of head_rescore.cuh::k_rescore_u4 for one candidate row."""
    groups = len(zps)
    il = [[0] * groups for _ in range(4)]
    sc = [bf16_to_f32(s) for s in scales_bf16]
    for g in range(groups):
        zp = zps[g]
        i0 = i1 = i2 = i3 = 0
        base = g * 32
        for c in range(32):
            v = codes[base + c] - zp
            p0, p1, p2, p3 = pd[base + c]
            i0 += v * p0
            i1 += v * p1
            i2 += v * p2
            i3 += v * p3
        il[0][g], il[1][g], il[2][g], il[3][g] = i0, i1, i2, i3
    part = [[0.0] * 4 for _ in range(ks)]
    for k in range(ks):
        g0 = (k * groups) // ks
        g1 = ((k + 1) * groups) // ks
        for t in range(4):
            tl = 0.0
            for g in range(g0, g1):
                fe0, fe1 = fe[g]
                fb = bits_f32((f32_bits(fe1) + (t << 26)) & 0xFFFFFFFF)
                tl = fma_rn(mul_rn(sc[g], fe0), mul_rn(f32_canon(float(il[t][g])), fb), tl)
            part[k][t] = tl
    val = 0.0
    for k in range(ks):
        s_k = add_rn(add_rn(part[k][0], part[k][1]), add_rn(part[k][2], part[k][3]))
        val = add_rn(val, s_k)
    return val


def reference_row_dot(codes: list, zps: list, scales_bf16: list, x_f32: list) -> float:
    """Reference GroupMatrix::row_dot from crates/sparkplug-core/src/reference/common.rs."""
    groups = len(zps)
    total = 0.0
    for g in range(groups):
        zp = float(zps[g])
        acc = 0.0
        base = g * 32
        for c in range(32):
            acc = add_rn(acc, mul_rn(f32_canon(float(codes[base + c]) - zp), x_f32[base + c]))
        total = add_rn(total, mul_rn(bf16_to_f32(scales_bf16[g]), acc))
    return total


def approx_dot_row(q2_w: list, x_f32: list) -> float:
    """Bit-exact Q2 approximate dot product starting from -0.0f (Rust f32 Sum neutral element)."""
    acc = bits_f32(0x80000000)
    for w, xv in zip(q2_w, x_f32):
        acc = fma_rn(w, xv, acc)
    return acc


def reference_candidates(approx_row: list, margin: float, min_rank: int, cap: int) -> tuple:
    """Exact candidate selection per reference/k13.rs::candidates + cap overflow rule."""
    order = [i for i, v in enumerate(approx_row) if not math.isnan(v)]
    order.sort(key=lambda i: (~order_key(approx_row[i]) & 0xFFFFFFFF, i))
    if not order:
        return [], False
    best = approx_row[order[0]]
    thr = add_rn(best, bits_f32(f32_bits(margin) ^ 0x80000000))
    kthr = order_key(thr)
    n_s = 0
    for rank, idx in enumerate(order):
        if rank < min_rank or order_key(approx_row[idx]) >= kthr:
            n_s += 1
        else:
            break
    overflow = n_s > cap
    return order[: min(n_s, cap)], overflow


def make_ctl_init(seed_tag: int) -> bytes:
    """SpkStepCtl with stale cand_count = [7; 8], stale flags_out = SPK_CTL_SCREEN_OVERFLOW, and
    distinctive non-zero sentinels in untouched fields to verify byte preservation."""
    buf = bytearray(CTL_BYTES)
    struct.pack_into("<Q", buf, 0, 0x1122334455660000 | seed_tag)  # request_seed
    struct.pack_into("<Q", buf, 8, 4096 + seed_tag)  # position
    struct.pack_into("<I", buf, 16, 2)  # rows
    struct.pack_into("<I", buf, 20, 1)  # k_drafts
    struct.pack_into("<Q", buf, 176, 4095 + seed_tag)  # context_len
    struct.pack_into("<I", buf, 192, 3 + seed_tag)  # slot_id
    struct.pack_into("<I", buf, 328, 1)  # commit_row
    struct.pack_into("<I", buf, 332, SPK_CTL_SCREEN_OVERFLOW)  # stale flags_out
    for r in range(8):
        struct.pack_into("<I", buf, 344 + 4 * r, 7)  # stale cand_count[0..7]
    struct.pack_into("<I", buf, 376, 0xCAFE0000 | seed_tag)  # active_routes
    return bytes(buf)


# ---- Deterministic synthetic fixture builder ---------------------------------------------------

def make_q2_spec_bank(x1_f32: list, rng_seed: int) -> dict:
    """Build compact Q2 row specs:
      - 64 general mixed-sign base specs ('base_0'..'base_63'): approx[0] = +0.0f, moderate approx[1]
      - 1 all-negative spec ('neg_zero'): all 512 Q2 weights < 0, so approx[0] = -0.0f (0x80000000)
      - 1 tie-boundary spec ('row1_tie'): aligned with x1 so approx[1] sits strictly above all base
        specs and strictly below the 500 top specs
      - 500 strictly-ordered top specs ('top_0'..'top_499'): monotonically descending approx[1] > T_tie
    """
    rng = Rng(rng_seed)
    step_choices = [f32_to_f16(s) for s in (0.015625, 0.0234375, 0.03125, 0.046875)]
    off_choices = [f32_to_f16(o) for o in (-0.0625, -0.046875, -0.03125, -0.015625)]

    specs = {}

    # 64 mixed-sign base specs (guaranteed to have both positive and negative weights -> approx[0] = +0.0f).
    for b in range(64):
        codes = [int(rng.next_u64() & 3) for _ in range(512)]
        codes[0] = 3  # ensure positive weight in group 0 -> approx[0] is +0.0f
        params = [
            (step_choices[int(rng.next_u64() % len(step_choices))], off_choices[int(rng.next_u64() % len(off_choices))])
            for _ in range(8)
        ]
        # Force group 0 code 3 > 0 (3 * 0.03125 - 0.03125 = +0.0625 > 0).
        params[0] = (f32_to_f16(0.03125), f32_to_f16(-0.03125))
        specs[f"base_{b}"] = (codes, params)

    # All-negative spec: weights in {-0.15625, -0.125, -0.09375, -0.0625}, all < 0 -> approx[0] = -0.0f.
    neg_codes = [int(rng.next_u64() & 3) for _ in range(512)]
    neg_params = [(f32_to_f16(0.03125), f32_to_f16(-0.15625))] * 8
    specs["neg_zero"] = (neg_codes, neg_params)

    # Sign-aligned base codes for x1: positive x1 -> code 3 (+), negative x1 -> code 0 (-).
    aligned_codes = [3 if xv >= 0.0 else 0 for xv in x1_f32]

    # Row-1 tie-boundary spec: step = 0.0078125 (2^-7), off = -0.01171875 -> codes 0/3 give -0.01171875 / +0.01171875.
    # For sum(|x1|) ~ 400, dot ~ +4.68 (well above base_0..63 and neg_zero, and within margin 10.0 of top_0).
    tie_step = f32_to_f16(0.0078125)
    tie_off = f32_to_f16(-0.01171875)
    specs["row1_tie"] = (aligned_codes, [(tie_step, tie_off)] * 8)

    # 500 strictly-above specs: base tie params on groups 1..7, stepping group 0's step/offset upward
    # by flipping exact codes in aligned_codes + group 0 scale so all 500 scores are strictly distinct,
    # strictly > T_tie, and within 3.5 of T_tie (so all 16,384 rows stay within margin = 10.0 of best!).
    pos_cols = [c for c in range(512) if x1_f32[c] > 0.0]
    neg_cols = [c for c in range(512) if x1_f32[c] < 0.0]
    assert len(pos_cols) >= 160 and len(neg_cols) >= 160
    # Use a slightly larger step (0.01171875, off = -0.017578125) on groups 0..7 and selectively step down
    # individual aligned columns from code 3->2 or 0->1 across ranks 0..499 so scores are strictly descending!
    hi_step = f32_to_f16(0.01171875)
    hi_off = f32_to_f16(-0.017578125)
    hi_params = [(hi_step, hi_off)] * 8
    # Sort columns by |x1[c]| ascending so toggling subsets gives cleanly distinct strictly decreasing sums.
    ranked_cols = sorted([c for c in range(512) if abs(x1_f32[c]) > 0.05], key=lambda c: (abs(x1_f32[c]), c))
    assert len(ranked_cols) >= 250
    top_specs_raw = []
    for r in range(500):
        c_row = list(aligned_codes)
        # Toggle a deterministic small subset of columns from full alignment (3->2 or 0->1) for distinct scores.
        # Ensure at least one weight stays > 0 so approx[0] = +0.0f.
        n_flip = r // 2
        step_pick = (r % 2)
        for k in range(n_flip):
            col = ranked_cols[k]
            c_row[col] = 2 if c_row[col] == 3 else 1
        if step_pick:
            col = ranked_cols[n_flip + 1]
            c_row[col] = 2 if c_row[col] == 3 else 1
        top_specs_raw.append((c_row, hi_params))
    for r, spec in enumerate(top_specs_raw):
        specs[f"top_{r}"] = spec

    return specs


def make_int4_tile_bank(n_templates: int, rng_seed: int) -> list:
    """Build n_templates distinct INT4G32_T16 tiles (4,736 B each) where every row in a tile has
    distinct codes/scales/zps so swapping id ^ 1 always alters the exact logit on non-zero x."""
    rng = Rng(rng_seed)
    scale_choices = [f32_to_bf16(s) for s in (0.015625, 0.0234375, 0.03125, 0.0390625, 0.046875, 0.0546875)]
    tiles = []
    for _ in range(n_templates):
        codes = [[int(rng.next_u64() & 15) for _ in range(512)] for _ in range(16)]
        scales = [[scale_choices[int(rng.next_u64() % len(scale_choices))] for _ in range(16)] for _ in range(16)]
        zps = [[int(5 + (rng.next_u64() % 6)) for _ in range(16)] for _ in range(16)]
        tiles.append(pack_int4_tile(codes, scales, zps))
    return tiles


def build_case0() -> dict:
    """Case 0: exact shape and call args of Case { acts: Acts::ZeroRow, ..Case::new(16384,512,2,512,10.0,8) }."""
    v, d, rows, cap, margin, min_rank, seed = 16384, 512, 2, 512, 10.0, 16, 8
    rng_x = Rng(seed)
    x0_bf16 = [0x0000] * d
    x1_bf16 = [f32_to_bf16(rng_x.normal()) for _ in range(d)]
    x0_f32 = [bf16_to_f32(b) for b in x0_bf16]
    x1_f32 = [bf16_to_f32(b) for b in x1_bf16]
    x_bytes = struct.pack(f"<{2 * d}H", *(x0_bf16 + x1_bf16))

    specs = make_q2_spec_bank(x1_f32, rng_seed=8080)

    # Evaluate every spec independently on Row 0 and Row 1.
    spec_approx0 = {}
    spec_approx1 = {}
    for name, (codes, params) in specs.items():
        w = q2_decoded_row(codes, params)
        a0 = approx_dot_row(w, x0_f32)
        a1 = approx_dot_row(w, x1_f32)
        # Verify exactness: fma_rn equals add_rn(acc, mul_rn(w, x)) bit-for-bit on finite inputs.
        acc_ref = bits_f32(0x80000000)
        for wv, xv in zip(w, x1_f32):
            acc_ref = add_rn(acc_ref, mul_rn(wv, xv))
        assert f32_bits(a1) == f32_bits(acc_ref), f"{name}: fma_rn diverged from reference sum"
        spec_approx0[name] = a0
        spec_approx1[name] = a1

    # Verify structural invariants of the spec bank:
    # 1. neg_zero produces -0.0f on Row 0; all other specs produce +0.0f on Row 0.
    assert f32_bits(spec_approx0["neg_zero"]) == 0x80000000
    for name, val in spec_approx0.items():
        if name != "neg_zero":
            assert f32_bits(val) == 0x00000000, f"{name} gave {hex(f32_bits(val))} on zero row"
    # 2. All 500 top specs strictly > row1_tie > max(base_*, neg_zero), and all within margin 10.0 of best.
    t_tie = spec_approx1["row1_tie"]
    top_vals = [spec_approx1[f"top_{r}"] for r in range(500)]
    min_top = min(top_vals)
    max_top = max(top_vals)
    max_base = max(spec_approx1[f"base_{b}"] for b in range(64))
    neg_val = spec_approx1["neg_zero"]
    min_all = min(spec_approx1.values())
    assert min_top > t_tie, f"min_top={min_top} <= t_tie={t_tie}"
    assert t_tie > max(max_base, neg_val), f"t_tie={t_tie} <= background={max(max_base, neg_val)}"
    assert min_all >= add_rn(max_top, -margin), f"min_all={min_all} < best-margin={max_top - margin}"

    # Assign each of the 16,384 head rows to a spec.
    neg_zero_ids = {3, 7, 15, 255, 511, 512, 1023, 16320, 16383}
    tie_ids = [
        # 10 in chunk 0 (0..1023)
        100, 200, 300, 400, 500, 600, 700, 800, 900, 1000,
        # 10 in chunk 1 (1024..2047): 1100 and 1200 win ranks 510..511; 1300..2000 lose at boundary!
        1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000,
        # 12 across higher blocks including partial tail block 17 (16320..16383)
        3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 12000, 14000, 16325, 16375,
    ]
    tie_id_set = set(tie_ids)
    assert len(tie_ids) == 32 and not (neg_zero_ids & tie_id_set)

    # Pick 500 well-spaced IDs for top_0..top_499 across all 18 blocks, explicitly including Block 17.
    top_ids = []
    # Include 4 winners inside partial tail block 17 (tiles 1020..1023 -> IDs 16320..16383).
    forced_tail = [16322, 16340, 16360, 16381]
    for tid in forced_tail:
        assert tid not in neg_zero_ids and tid not in tie_id_set
        top_ids.append(tid)
    cur = 20
    while len(top_ids) < 500:
        if cur not in neg_zero_ids and cur not in tie_id_set and cur not in top_ids:
            top_ids.append(cur)
        cur = (cur + 31) % v
    assert len(set(top_ids)) == 500
    top_id_map = {tid: f"top_{r}" for r, tid in enumerate(top_ids)}

    row_spec_names = []
    for i in range(v):
        if i in neg_zero_ids:
            row_spec_names.append("neg_zero")
        elif i in tie_id_set:
            row_spec_names.append("row1_tie")
        elif i in top_id_map:
            row_spec_names.append(top_id_map[i])
        else:
            row_spec_names.append(f"base_{(i * 13 + (i >> 4) * 7) & 63}")

    # Pack Q2 codes & params tile by tile (1,024 tiles).
    # Cache packed base-only tiles? There are only 1,024 tiles and packing a tile takes ~0.1ms;
    # optimize by caching identical 16-row tile signatures.
    codes_chunks = []
    params_chunks = []
    tile_cache = {}
    for t in range(v // 16):
        sig = tuple(row_spec_names[16 * t : 16 * t + 16])
        cached = tile_cache.get(sig)
        if cached is None:
            tc = [specs[nm][0] for nm in sig]
            tp = [specs[nm][1] for nm in sig]
            cached = pack_q2_tile(tc, tp)
            tile_cache[sig] = cached
        codes_chunks.append(cached[0])
        params_chunks.append(cached[1])
    codes_bytes = b"".join(codes_chunks)
    params_bytes = b"".join(params_chunks)

    # Pack INT4G32_T16 head from 64 distinct templates.
    int4_templates = make_int4_tile_bank(64, rng_seed=8081)
    head_bytes = b"".join(int4_templates[(t * 5 + (t >> 3)) & 63] for t in range(v // 16))

    # Independent oracle outputs.
    approx0 = [spec_approx0[nm] for nm in row_spec_names]
    approx1 = [spec_approx1[nm] for nm in row_spec_names]
    ids0, ov0 = reference_candidates(approx0, margin, min_rank, cap)
    ids1, ov1 = reference_candidates(approx1, margin, min_rank, cap)

    assert ids0 == list(range(512)), "Row 0 must select [0..511] in exact ascending ID order"
    assert ov0 is True and ov1 is True
    assert len(ids1) == 512
    assert ids1[500:512] == tie_ids[:12], f"Row 1 tie boundary mismatch: {ids1[500:512]}"

    ks = u4_ks_for_shape(v, d)
    assert ks == 2
    pd0, fe0 = stage_u4_row(x0_bf16)
    pd1, fe1 = stage_u4_row(x1_bf16)

    def rescore_row_list(ids: list, pd: list, fe: list, x_f32: list) -> tuple:
        u4_vals = []
        ref_vals = []
        for cid in ids:
            t_idx = cid >> 4
            r_in_t = cid & 15
            tile_b = int4_templates[(t_idx * 5 + (t_idx >> 3)) & 63]
            c_row, z_row, s_row = decode_int4_row_from_tile(tile_b, r_in_t, d)
            u4_vals.append(rescore_u4_row(c_row, z_row, s_row, pd, fe, ks))
            ref_vals.append(reference_row_dot(c_row, z_row, s_row, x_f32))
        return u4_vals, ref_vals

    logits0, ref0 = rescore_row_list(ids0, pd0, fe0, x0_f32)
    logits1, ref1 = rescore_row_list(ids1, pd1, fe1, x1_f32)

    assert all(f32_bits(val) == 0x00000000 for val in logits0)
    assert all(f32_bits(val) == 0x00000000 for val in ref0)
    num = sum((a - b) ** 2 for a, b in zip(logits1, ref1))
    den = sum(b ** 2 for b in ref1)
    rel_err = math.sqrt(num / den) if den > 0.0 else math.sqrt(num)
    assert rel_err <= 2e-3, f"Case 0 Row 1 rescore rel_err {rel_err:.3e} > 2e-3"

    # Confirm id ^ 1 produces a strictly different logit on Case 0 Row 1 slot 0 (for falsifier sensitivity).
    alt_id = ids1[0] ^ 1
    alt_tile = int4_templates[((alt_id >> 4) * 5 + (alt_id >> 7)) & 63]
    ac, az, as_ = decode_int4_row_from_tile(alt_tile, alt_id & 15, d)
    alt_logit = rescore_u4_row(ac, az, as_, pd1, fe1, ks)
    assert f32_bits(alt_logit) != f32_bits(logits1[0]), "id ^ 1 did not alter Row 1 slot 0 logit"

    ctl_init = make_ctl_init(seed_tag=0x10)
    ctl_want = bytearray(ctl_init)
    struct.pack_into("<I", ctl_want, 332, SPK_CTL_SCREEN_OVERFLOW)  # cleared then re-set by overflow
    struct.pack_into("<II", ctl_want, 344, 512, 512)

    return {
        "name": "zero_row_overflow",
        "v": v,
        "d": d,
        "rows": rows,
        "cap": cap,
        "min_rank": min_rank,
        "margin": margin,
        "head": head_bytes,
        "codes": codes_bytes,
        "params": params_bytes,
        "x": x_bytes,
        "ctl_init": ctl_init,
        "want_approx": struct.pack(f"<{2 * v}f", *(approx0 + approx1)),
        "want_ids_rows": [struct.pack(f"<{len(ids0)}I", *ids0), struct.pack(f"<{len(ids1)}I", *ids1)],
        "want_logits_rows": [struct.pack(f"<{len(logits0)}f", *logits0), struct.pack(f"<{len(logits1)}f", *logits1)],
        "want_counts": [len(ids0), len(ids1)],
        "want_overflow": True,
        "want_ctl": bytes(ctl_want),
        "rel_err_row1": rel_err,
        "row1_tie_ids_kept": tie_ids[:12],
        "row1_tie_ids_dropped": tie_ids[12:],
        "neg_zero_ids_low": sorted(i for i in neg_zero_ids if i < 512),
    }


def build_case1() -> dict:
    """Case 1: flag-clear & untouched-tail control (V=512, D=512, rows=2, cap=512, margin=0.0, min_rank=16).
    Starts with stale SPK_CTL_SCREEN_OVERFLOW = 1 and stale cand_count = [7; 8].
    Row 0 is all zeros (exact n_s == cap = 512 -> NO overflow); Row 1 keeps 16 candidates (< 512)
    leaving slots 16..511 untouched at FILL. flags_out must clear to 0."""
    v, d, rows, cap, margin, min_rank, seed = 512, 512, 2, 512, 0.0, 16, 18
    rng_x = Rng(seed)
    x0_bf16 = [0x0000] * d
    x1_bf16 = [f32_to_bf16(rng_x.normal()) for _ in range(d)]
    x0_f32 = [bf16_to_f32(b) for b in x0_bf16]
    x1_f32 = [bf16_to_f32(b) for b in x1_bf16]
    x_bytes = struct.pack(f"<{2 * d}H", *(x0_bf16 + x1_bf16))

    specs = make_q2_spec_bank(x1_f32, rng_seed=8180)
    spec_approx0 = {}
    spec_approx1 = {}
    for name, (codes, params) in specs.items():
        w = q2_decoded_row(codes, params)
        spec_approx0[name] = approx_dot_row(w, x0_f32)
        spec_approx1[name] = approx_dot_row(w, x1_f32)

    neg_zero_ids = {3, 7, 15, 255, 511}
    # Place 20 strictly-distinct top rows across all 32 tiles (including last tile 31, IDs 496..511).
    top20_ids = [505, 490, 444, 401, 377, 333, 289, 240, 211, 188, 152, 129, 98, 72, 55, 41, 27, 18, 11, 2]
    assert len(set(top20_ids)) == 20 and not (set(top20_ids) & neg_zero_ids)
    # Pick 20 top specs with strictly distinct approx1 scores.
    distinct_top = []
    seen_bits = set()
    for r in range(500):
        nm = f"top_{r}"
        b = f32_bits(spec_approx1[nm])
        if b not in seen_bits:
            seen_bits.add(b)
            distinct_top.append(nm)
            if len(distinct_top) == 20:
                break
    assert len(distinct_top) == 20
    top20_map = dict(zip(top20_ids, distinct_top))

    row_spec_names = []
    for i in range(v):
        if i in neg_zero_ids:
            row_spec_names.append("neg_zero")
        elif i in top20_map:
            row_spec_names.append(top20_map[i])
        else:
            row_spec_names.append(f"base_{(i * 11 + (i >> 4) * 5) & 63}")

    codes_chunks = []
    params_chunks = []
    for t in range(v // 16):
        sig = row_spec_names[16 * t : 16 * t + 16]
        c_b, p_b = pack_q2_tile([specs[nm][0] for nm in sig], [specs[nm][1] for nm in sig])
        codes_chunks.append(c_b)
        params_chunks.append(p_b)
    codes_bytes = b"".join(codes_chunks)
    params_bytes = b"".join(params_chunks)

    int4_templates = make_int4_tile_bank(32, rng_seed=8181)
    head_bytes = b"".join(int4_templates[t] for t in range(v // 16))

    approx0 = [spec_approx0[nm] for nm in row_spec_names]
    approx1 = [spec_approx1[nm] for nm in row_spec_names]
    ids0, ov0 = reference_candidates(approx0, margin, min_rank, cap)
    ids1, ov1 = reference_candidates(approx1, margin, min_rank, cap)

    assert ids0 == list(range(512)) and ov0 is False
    assert len(ids1) == 16 and ov1 is False

    ks = u4_ks_for_shape(v, d)
    assert ks == 4
    pd0, fe0 = stage_u4_row(x0_bf16)
    pd1, fe1 = stage_u4_row(x1_bf16)

    def rescore_row_list(ids: list, pd: list, fe: list, x_f32: list) -> tuple:
        u4_vals = []
        ref_vals = []
        for cid in ids:
            t_idx = cid >> 4
            r_in_t = cid & 15
            c_row, z_row, s_row = decode_int4_row_from_tile(int4_templates[t_idx], r_in_t, d)
            u4_vals.append(rescore_u4_row(c_row, z_row, s_row, pd, fe, ks))
            ref_vals.append(reference_row_dot(c_row, z_row, s_row, x_f32))
        return u4_vals, ref_vals

    logits0, ref0 = rescore_row_list(ids0, pd0, fe0, x0_f32)
    logits1, ref1 = rescore_row_list(ids1, pd1, fe1, x1_f32)

    assert all(f32_bits(val) == 0x00000000 for val in logits0)
    assert all(f32_bits(val) == 0x00000000 for val in ref0)
    num = sum((a - b) ** 2 for a, b in zip(logits1, ref1))
    den = sum(b ** 2 for b in ref1)
    rel_err = math.sqrt(num / den) if den > 0.0 else math.sqrt(num)
    assert rel_err <= 2e-3, f"Case 1 Row 1 rescore rel_err {rel_err:.3e} > 2e-3"

    ctl_init = make_ctl_init(seed_tag=0x20)
    ctl_want = bytearray(ctl_init)
    struct.pack_into("<I", ctl_want, 332, 0)  # stale SPK_CTL_SCREEN_OVERFLOW MUST be cleared to 0
    struct.pack_into("<II", ctl_want, 344, 512, 16)

    return {
        "name": "flag_clear_and_tail_control",
        "v": v,
        "d": d,
        "rows": rows,
        "cap": cap,
        "min_rank": min_rank,
        "margin": margin,
        "head": head_bytes,
        "codes": codes_bytes,
        "params": params_bytes,
        "x": x_bytes,
        "ctl_init": ctl_init,
        "want_approx": struct.pack(f"<{2 * v}f", *(approx0 + approx1)),
        "want_ids_rows": [struct.pack(f"<{len(ids0)}I", *ids0), struct.pack(f"<{len(ids1)}I", *ids1)],
        "want_logits_rows": [struct.pack(f"<{len(logits0)}f", *logits0), struct.pack(f"<{len(logits1)}f", *logits1)],
        "want_counts": [len(ids0), len(ids1)],
        "want_overflow": False,
        "want_ctl": bytes(ctl_want),
        "rel_err_row1": rel_err,
        "neg_zero_ids_low": sorted(neg_zero_ids),
    }


def serialize_inputs(cases: list) -> bytes:
    parts = [b"HZT1", struct.pack("<II", 1, len(cases))]
    for c in cases:
        parts.append(
            struct.pack(
                "<11I",
                c["v"],
                c["d"],
                c["rows"],
                c["cap"],
                c["min_rank"],
                f32_bits(c["margin"]),
                len(c["head"]),
                len(c["codes"]),
                len(c["params"]),
                len(c["x"]),
                len(c["ctl_init"]),
            )
        )
        parts.extend([c["head"], c["codes"], c["params"], c["x"], c["ctl_init"]])
    return b"".join(parts)


def expected_bundle() -> tuple:
    cases = [build_case0(), build_case1()]
    inputs_blob = serialize_inputs(cases)
    digests = {"inputs": hashlib.sha256(inputs_blob).hexdigest()}
    for idx, c in enumerate(cases):
        digests[f"case{idx}_approx"] = hashlib.sha256(c["want_approx"]).hexdigest()
        digests[f"case{idx}_cand_ids"] = hashlib.sha256(b"".join(c["want_ids_rows"])).hexdigest()
        digests[f"case{idx}_cand_logits"] = hashlib.sha256(b"".join(c["want_logits_rows"])).hexdigest()
        digests[f"case{idx}_ctl"] = hashlib.sha256(c["want_ctl"]).hexdigest()
    return cases, inputs_blob, digests


# ---- Fault mutations and pre-execution predictions ---------------------------------------------
# Each entry: (target_file, old, new, predicted_first_diff)
# predicted_first_diff = (case_index, field_name, element_index, guard_mask)
#   field_name in {"cand_ids", "cand_logits", "ctl", "tail_cand_ids", "guard"}
FAULTS = {
    "tie_boundary_drop_511": (
        "k13_screen.cu",
        "      const bool tie = !isnan(x) && order_key(x) == k;",
        "      const bool tie = !isnan(x) && order_key(x) == k && i != 511u;",
        (0, "cand_ids", 511, 0),
    ),
    "tie_boundary_id_shift": (
        "k13_screen.cu",
        "      const uint32_t i = i0 + tid;\n      const float x = i < p.v ? a[i] : NAN;",
        "      const uint32_t i = (i0 + tid + 1u) % p.v;\n      const float x = i < p.v ? a[i] : NAN;",
        (0, "cand_ids", 0, 0),
    ),
    "neg_zero_tie_misselection": (
        "k13_screen.cu",
        "  if ((u & 0x7FFFFFFFu) == 0u) u = 0u;",
        "  /* fault: keep -0.0 below +0.0 */",
        (0, "cand_ids", 3, 0),
    ),
    "tie_boundary_reverse_chunk": (
        "k13_screen.cu",
        "      const uint32_t i = i0 + tid;\n      const float x = i < p.v ? a[i] : NAN;",
        "      const uint32_t i = i0 + (blockDim.x - 1u - tid);\n      const float x = i < p.v ? a[i] : NAN;",
        (0, "cand_ids", 0, 0),
    ),
    "stale_overflow_flag_not_cleared": (
        "k13_screen.cu",
        "  if (tid < p.entries) atomicAnd(&row_at(p.ctl, p.ctl_stride, tid)->flags_out, ~(uint32_t)SPK_CTL_SCREEN_OVERFLOW);",
        "  /* fault: stale SCREEN_OVERFLOW left set */",
        (1, "ctl", 332, 0),
    ),
    "overflow_flag_omitted": (
        "k13_screen.cu",
        "    if (n_s > p.cap) atomicOr(&ctl->flags_out, (uint32_t)SPK_CTL_SCREEN_OVERFLOW);",
        "    /* fault: SCREEN_OVERFLOW not set */",
        (0, "ctl", 332, 0),
    ),
    "overflow_at_exact_cap": (
        "k13_screen.cu",
        "    if (n_s > p.cap) atomicOr(&ctl->flags_out, (uint32_t)SPK_CTL_SCREEN_OVERFLOW);",
        "    if (n_s >= p.cap) atomicOr(&ctl->flags_out, (uint32_t)SPK_CTL_SCREEN_OVERFLOW);",
        (1, "ctl", 332, 0),
    ),
    "cand_count_short_by_one": (
        "k13_screen.cu",
        "    ctl->cand_count[m - e * p.entry_rows] = n;",
        "    ctl->cand_count[m - e * p.entry_rows] = n - 1u;",
        (0, "cand_logits", 511, 0),
    ),
    "collect_quarter_skips_slow_path": (
        "k13_screen.cu",
        "    const bool pass = i < b1 && x >= lo;",
        "    const bool pass = i < b1 && (i & 3u) == 0u && x >= lo;",
        (0, "cand_ids", 1, 0),
    ),
    "untouched_tail_overwrite": (
        "k13_screen.cu",
        "  for (uint32_t i = tid; i < n; i += blockDim.x) ids[i] = (uint32_t)s[i];",
        "  for (uint32_t i = tid; i < n; i += blockDim.x) ids[i] = (uint32_t)s[i];\n  if (tid == 0 && n < p.cap) ids[n] = 0u;",
        (1, "tail_cand_ids", 512 + 16, 0),
    ),
    "guard_overrun_cand_ids_post": (
        "k13_screen.cu",
        "  for (uint32_t i = tid; i < n; i += blockDim.x) ids[i] = (uint32_t)s[i];",
        "  for (uint32_t i = tid; i < n; i += blockDim.x) ids[i] = (uint32_t)s[i];\n  if (tid == 0 && m + 1u == gridDim.x) ids[p.cap] = 0u;",
        (0, "guard", 0, GUARD_IDS_POST),
    ),
    "guard_overrun_ctl_post": (
        "k13_screen.cu",
        "    ctl->cand_count[m - e * p.entry_rows] = n;",
        "    ctl->cand_count[m - e * p.entry_rows] = n;\n    ((uint32_t*)ctl)[sizeof(SpkStepCtl) / sizeof(uint32_t)] = 0u;",
        (0, "guard", 0, GUARD_CTL_POST),
    ),
    "rescore_wrong_candidate_id": (
        "head_rescore.cuh",
        "    const uint32_t id = ids[i];\n    const uint8_t* tp = p.head + (uint64_t)(id >> 4) * p.stride;",
        "    const uint32_t id = ids[i] ^ 1u;\n    const uint8_t* tp = p.head + (uint64_t)(id >> 4) * p.stride;",
        (0, "cand_logits", 512, 0),
    ),
}


def replace_once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        sys.exit(f"INVALID_CASE: {label}: target substring appears {n} times (expected 1)")
    return text.replace(old, new, 1)


def lower_rescore_header(text: str) -> str:
    for idx, (old, new) in enumerate(RESCORE_CHEVRON_LOWERINGS):
        text = replace_once(text, old, new, f"chevron_lowering[{idx}]")
    if "<<<" in text:
        sys.exit("INVALID_CASE: unlowered <<< remaining in head_rescore.cuh")
    return text


def expected_capture_len(cases: list) -> int:
    total = 0
    for c in cases:
        approx_b = c["rows"] * c["v"] * 4
        cand_b = c["rows"] * c["cap"] * 4
        total += (2 * GUARD + approx_b) + (2 * GUARD + cand_b) + (2 * GUARD + cand_b) + (2 * GUARD + CTL_BYTES) + 1
    return total


def parse_capture(cases: list, data: bytes, fill: int) -> list:
    pos = 0
    out = []
    guard_want = bytes([fill]) * GUARD
    for c in cases:
        approx_b = c["rows"] * c["v"] * 4
        cand_b = c["rows"] * c["cap"] * 4

        def take_guarded(payload_len: int, pre_bit: int, post_bit: int, gmask: int) -> tuple:
            nonlocal pos
            pre = data[pos : pos + GUARD]
            pos += GUARD
            pay = data[pos : pos + payload_len]
            pos += payload_len
            post = data[pos : pos + GUARD]
            pos += GUARD
            if pre != guard_want:
                gmask |= pre_bit
            if post != guard_want:
                gmask |= post_bit
            return pay, gmask

        gmask = 0
        approx_pay, gmask = take_guarded(approx_b, GUARD_APPROX_PRE, GUARD_APPROX_POST, gmask)
        ids_pay, gmask = take_guarded(cand_b, GUARD_IDS_PRE, GUARD_IDS_POST, gmask)
        logits_pay, gmask = take_guarded(cand_b, GUARD_LOGITS_PRE, GUARD_LOGITS_POST, gmask)
        ctl_pay, gmask = take_guarded(CTL_BYTES, GUARD_CTL_PRE, GUARD_CTL_POST, gmask)
        scratch_ok = data[pos]
        pos += 1
        if scratch_ok != 1:
            gmask |= GUARD_SCRATCH
        out.append({
            "approx": approx_pay,
            "ids": ids_pay,
            "logits": logits_pay,
            "ctl": ctl_pay,
            "guard_mask": gmask,
        })
    assert pos == len(data)
    return out


def first_u32_diff(want: bytes, got: bytes):
    n = min(len(want), len(got)) // 4
    for i in range(n):
        if want[4 * i : 4 * i + 4] != got[4 * i : 4 * i + 4]:
            return i
    return n if len(want) != len(got) else None


def first_byte_diff(want: bytes, got: bytes):
    n = min(len(want), len(got))
    for i in range(n):
        if want[i] != got[i]:
            return i
    return n if len(want) != len(got) else None


def judge(cases: list, runs: list) -> tuple:
    """Return (status, report_lines, per_run_first_diffs)."""
    want_len = expected_capture_len(cases)
    if any(len(r) != want_len for r in runs):
        return MISMATCH, [f"capture length mismatch: got {[len(r) for r in runs]}, want {want_len}"], [None, None]

    parsed = [parse_capture(cases, r, f) for r, f in zip(runs, FILLS)]
    status = MATCH
    report = []
    first_diffs = [None, None]

    def record_diff(run_idx: int, item):
        if first_diffs[run_idx] is None:
            first_diffs[run_idx] = item

    for idx, c in enumerate(cases):
        name = c["name"]
        cap = c["cap"]
        counts = c["want_counts"]
        pa, pb = parsed[0][idx], parsed[1][idx]

        for run_idx, (p, fill) in enumerate(((pa, FILLS[0]), (pb, FILLS[1]))):
            if p["guard_mask"] != 0:
                status = max(status, MISMATCH)
                report.append(f"{name}: run {'AB'[run_idx]} guard violation mask=0x{p['guard_mask']:03x}")
                record_diff(run_idx, (idx, "guard", 0, p["guard_mask"]))

        # Logical written slices for cand_ids and cand_logits (using expected counts) + untouched tail check.
        def split_written_and_check_tails(raw_buf: bytes, field_prefix: str, run_idx: int, fill: int) -> bytes:
            nonlocal status
            written = []
            for r, cnt in enumerate(counts):
                row_off = r * cap * 4
                written.append(raw_buf[row_off : row_off + cnt * 4])
                tail = raw_buf[row_off + cnt * 4 : row_off + cap * 4]
                if tail != bytes([fill]) * len(tail):
                    status = max(status, MISMATCH)
                    bad_off = next(i for i, b in enumerate(tail) if b != fill)
                    bad_slot = r * cap + cnt + (bad_off // 4)
                    report.append(f"{name}: run {'AB'[run_idx]} modified untouched tail of {field_prefix} at slot {bad_slot}")
                    record_diff(run_idx, (idx, f"tail_{field_prefix}", bad_slot, 0))
            return b"".join(written)

        ids_a = split_written_and_check_tails(pa["ids"], "cand_ids", 0, FILLS[0])
        ids_b = split_written_and_check_tails(pb["ids"], "cand_ids", 1, FILLS[1])
        logits_a = split_written_and_check_tails(pa["logits"], "cand_logits", 0, FILLS[0])
        logits_b = split_written_and_check_tails(pb["logits"], "cand_logits", 1, FILLS[1])

        want_ids = b"".join(c["want_ids_rows"])
        want_logits = b"".join(c["want_logits_rows"])

        checks = (
            ("approx", c["want_approx"], FROZEN[f"case{idx}_approx"], pa["approx"], pb["approx"], first_u32_diff),
            ("cand_ids", want_ids, FROZEN[f"case{idx}_cand_ids"], ids_a, ids_b, first_u32_diff),
            ("cand_logits", want_logits, FROZEN[f"case{idx}_cand_logits"], logits_a, logits_b, first_u32_diff),
            ("ctl", c["want_ctl"], FROZEN[f"case{idx}_ctl"], pa["ctl"], pb["ctl"], first_byte_diff),
        )
        for field, want_b, pin, ga, gb, diff_fn in checks:
            st, lines = compare(want_b, pin, ga, gb)
            status = max(status, st)
            report.extend(f"{name}.{field}: {ln}" for ln in lines)
            for run_idx, got_b in enumerate((ga, gb)):
                at = diff_fn(want_b, got_b)
                if at is not None:
                    record_diff(run_idx, (idx, field, at, 0))

    return status, report, first_diffs


def synthetic_capture_from_oracle(cases: list, fill: int) -> bytes:
    """Assemble an oracle-exact capture buffer for offline judge round-trip verification."""
    guard_b = bytes([fill]) * GUARD
    parts = []
    for c in cases:
        cap = c["cap"]
        ids_padded = []
        logits_padded = []
        for r in range(c["rows"]):
            cnt = c["want_counts"][r]
            tail = bytes([fill]) * ((cap - cnt) * 4)
            ids_padded.append(c["want_ids_rows"][r] + tail)
            logits_padded.append(c["want_logits_rows"][r] + tail)
        parts.extend([
            guard_b, c["want_approx"], guard_b,
            guard_b, b"".join(ids_padded), guard_b,
            guard_b, b"".join(logits_padded), guard_b,
            guard_b, c["want_ctl"], guard_b,
            b"\x01",
        ])
    return b"".join(parts)


def verify_sparkplug_pins(sparkplug: Path) -> tuple:
    for rel, digest in SOURCES.items():
        p = sparkplug / rel
        if not p.is_file():
            sys.exit(f"INVALID_CASE: missing pinned source {rel}")
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != digest:
            sys.exit(f"INVALID_CASE: {rel} digest {actual} != pinned {digest}")
    hs_bytes = (sparkplug / "crates/sparkplug-cuda/tests/head_screen.rs").read_bytes()
    hs_blob = hashlib.sha1(f"blob {len(hs_bytes)}\0".encode() + hs_bytes).hexdigest()
    if hs_blob != HEAD_SCREEN_RS_BLOB_SHA1:
        sys.exit(f"INVALID_CASE: head_screen.rs blob {hs_blob} != pinned {HEAD_SCREEN_RS_BLOB_SHA1}")
    subprocess.run(
        ["sha256sum", "--strict", "--quiet", "-c", ROOT / "adapters/sparkplug/source.sha256"],
        cwd=sparkplug,
        check=True,
    )
    k13_text = (sparkplug / KERNEL).read_text()
    rescore_text = (sparkplug / RESCORE_HEADER).read_text()
    lowered_rescore = lower_rescore_header(rescore_text)
    for fname, (target, old, new, _) in FAULTS.items():
        src = k13_text if target == "k13_screen.cu" else lowered_rescore
        replace_once(src, old, new, f"fault:{fname}")
    return k13_text, lowered_rescore


def build_program(folder: Path, name: str, k13_path: Path, sparkplug: Path, core_o: Path, api_o: Path) -> Path:
    cuda = sparkplug / "crates/sparkplug-cuda"
    program = folder / name
    # Include temp folder FIRST so `#include "head_rescore.cuh"` selects the lowered ephemeral copy.
    includes = [
        folder,
        ROOT / "adapters/sparkplug",
        ROOT / "emu",
        ROOT / "emu/include",
        cuda / "kernels",
        cuda / "shim",
        cuda / "include",
    ]
    subprocess.run(
        [
            "g++",
            *FLAGS,
            *(f"-I{x}" for x in includes),
            f'-DK13_SCREEN_SOURCE="{k13_path}"',
            Path(__file__).resolve().parent / "head_zero_ties.cpp",
            ROOT / "adapters/sparkplug/runtime.cpp",
            core_o,
            api_o,
            "-o",
            program,
        ],
        check=True,
    )
    return program


def capture_run(program: Path, inputs_path: Path, out_path: Path, fill: int) -> bytes:
    out_path.unlink(missing_ok=True)
    subprocess.run([program, inputs_path, out_path, str(GUARD), str(fill)], check=True)
    return out_path.read_bytes()


def check_oracle(sparkplug: Path = None) -> int:
    cases, inputs_blob, digests = expected_bundle()
    mismatched = [k for k, v in digests.items() if FROZEN.get(k) != v]
    if mismatched:
        print("ORACLE_PIN_MISMATCH:")
        for k in mismatched:
            print(f"  {k}: computed={digests[k]} frozen={FROZEN.get(k)}")
        return INVALID_CASE

    # Offline round-trip check of judge() on synthetic oracle captures + synthetic fault probes.
    runs = [synthetic_capture_from_oracle(cases, f) for f in FILLS]
    status, report, diffs = judge(cases, runs)
    if status != MATCH or diffs != [None, None]:
        print("ORACLE_JUDGE_ROUNDTRIP_FAIL:", report, diffs)
        return INVALID_CASE

    # Verify judge() locates key synthetic fault classes at exact predicted coordinates.
    c0_approx_sec = 2 * GUARD + cases[0]["rows"] * cases[0]["v"] * 4
    c0_ids_sec = 2 * GUARD + cases[0]["rows"] * cases[0]["cap"] * 4
    c0_logits_sec = c0_ids_sec
    c0_ctl_sec = 2 * GUARD + CTL_BYTES
    c0_total = c0_approx_sec + c0_ids_sec + c0_logits_sec + c0_ctl_sec + 1

    c1_approx_sec = 2 * GUARD + cases[1]["rows"] * cases[1]["v"] * 4
    c1_ids_sec = 2 * GUARD + cases[1]["rows"] * cases[1]["cap"] * 4
    c1_logits_sec = c1_ids_sec

    def probe_mut(mut_fn, want_diff, label):
        mut_runs = [mut_fn(bytearray(r)) for r in runs]
        st, _, obs = judge(cases, [bytes(r) for r in mut_runs])
        if st != MISMATCH or obs != [want_diff, want_diff]:
            print(f"ORACLE_SYNTHETIC_PROBE_FAIL({label}): status={st}, obs={obs}, want={want_diff}")
            sys.exit(INVALID_CASE)

    # Probe 1: tie-boundary misselection at Case 0 Row 0 slot 511 (512 instead of 511).
    def _mut_tie511(buf):
        off = c0_approx_sec + GUARD + 511 * 4
        struct.pack_into("<I", buf, off, 512)
        return buf

    probe_mut(_mut_tie511, (0, "cand_ids", 511, 0), "tie_boundary_drop_511")

    # Probe 2: stale overflow flag left set on Case 1 ctl.flags_out (byte 332).
    def _mut_flag_clear(buf):
        off = c0_total + c1_approx_sec + c1_ids_sec + c1_logits_sec + GUARD + 332
        struct.pack_into("<I", buf, off, SPK_CTL_SCREEN_OVERFLOW)
        return buf

    probe_mut(_mut_flag_clear, (1, "ctl", 332, 0), "stale_overflow_flag_not_cleared")

    # Probe 3: untouched tail write on Case 1 Row 1 cand_ids slot 16.
    def _mut_tail(buf):
        off = c0_total + c1_approx_sec + GUARD + (512 + 16) * 4
        struct.pack_into("<I", buf, off, 0)
        return buf

    probe_mut(_mut_tail, (1, "tail_cand_ids", 528, 0), "untouched_tail_overwrite")

    # Probe 4: post-guard overrun on Case 0 cand_ids.
    def _mut_guard_ids(buf):
        off = c0_approx_sec + GUARD + cases[0]["rows"] * cases[0]["cap"] * 4
        struct.pack_into("<I", buf, off, 0)
        return buf

    probe_mut(_mut_guard_ids, (0, "guard", 0, GUARD_IDS_POST), "guard_overrun_cand_ids_post")

    # Probe 5: post-guard overrun on Case 0 ctl.
    def _mut_guard_ctl(buf):
        off = c0_approx_sec + c0_ids_sec + c0_logits_sec + GUARD + CTL_BYTES
        struct.pack_into("<I", buf, off, 0)
        return buf

    probe_mut(_mut_guard_ctl, (0, "guard", 0, GUARD_CTL_POST), "guard_overrun_ctl_post")

    if sparkplug is not None:
        verify_sparkplug_pins(sparkplug)

    print(
        f"ORACLE_OK: {len(cases)} cases, inputs={len(inputs_blob)} B ({digests['inputs'][:12]}), "
        f"case0_rel={cases[0]['rel_err_row1']:.3e}, case1_rel={cases[1]['rel_err_row1']:.3e}, "
        f"neg_zero_low={cases[0]['neg_zero_ids_low']}, row1_tie_kept={cases[0]['row1_tie_ids_kept']}, "
        f"faults={len(FAULTS)}"
    )
    return 0


def main() -> int:
    args = sys.argv[1:]
    if args and args[0] == "--check-oracle":
        if len(args) > 2:
            sys.exit(__doc__)
        sp = Path(args[1]).resolve() if len(args) == 2 else None
        return check_oracle(sp)

    if len(args) not in (1, 2) or (len(args) == 2 and args[1] != "--falsify"):
        sys.exit(__doc__)

    sparkplug = Path(args[0]).resolve()
    falsify = len(args) == 2

    cases, inputs_blob, digests = expected_bundle()
    for k, digest in digests.items():
        if FROZEN.get(k) != digest:
            sys.exit(f"INVALID_CASE: {k} digest {digest} != frozen {FROZEN.get(k)}")

    k13_text, lowered_rescore = verify_sparkplug_pins(sparkplug)

    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        inputs_path = folder / "inputs.bin"
        inputs_path.write_bytes(inputs_blob)
        rescore_path = folder / "head_rescore.cuh"
        rescore_path.write_text(lowered_rescore)
        k13_clean_path = folder / "k13_screen.cu"
        k13_clean_path.write_text(k13_text)

        core_o = folder / "core.o"
        api_o = folder / "api.o"
        emu_inc = [f"-I{ROOT / 'emu'}", f"-I{ROOT / 'emu/include'}"]
        subprocess.run(["g++", *FLAGS, *emu_inc, "-c", ROOT / "emu/cuda_emu.cpp", "-o", core_o], check=True)
        subprocess.run(["g++", *FLAGS, *emu_inc, "-c", ROOT / "emu/api.cpp", "-o", api_o], check=True)

        def run_variant(label: str, k13_src: str, rescore_src: str):
            rescore_path.write_text(rescore_src)
            src_path = folder / f"{label}_k13.cu"
            src_path.write_text(k13_src)
            prog = build_program(folder, label, src_path, sparkplug, core_o, api_o)
            out_path = folder / f"{label}.out"
            runs = [capture_run(prog, inputs_path, out_path, fill) for fill in FILLS]
            return judge(cases, runs)

        status, report, diffs = run_variant("baseline", k13_text, lowered_rescore)
        print(
            "head_zero_ties (2 cases: Case0 16384x512 ZeroRow slow-path/overflow + Case1 512x512 flag-clear/tail + 8 refusals): "
            + ("MATCH" if status == MATCH else "MISMATCH")
            + " (CPU emulator bytes; full_head/K03/GPU NOT_OBSERVED)"
        )
        print("  " + "\n  ".join(report))
        if status != MATCH or not falsify:
            return status

        missed = 0
        for idx, (fname, (target, old, new, predicted)) in enumerate(FAULTS.items()):
            if target == "k13_screen.cu":
                k13_mut = replace_once(k13_text, old, new, f"fault:{fname}")
                res_mut = lowered_rescore
            else:
                k13_mut = k13_text
                res_mut = replace_once(lowered_rescore, old, new, f"fault:{fname}")
            st, rep, obs = run_variant(f"fault{idx}", k13_mut, res_mut)
            ok = st == MISMATCH and obs == [predicted, predicted]
            missed += not ok
            print(f"{'caught' if ok else 'FALSIFIER_MISSED'}: {fname}; predicted {predicted}, observed {obs}")
            print("  " + "\n  ".join(rep[:6]))

        print(f"{len(FAULTS) - missed} of {len(FAULTS)} faults caught at the predicted place")
        return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
