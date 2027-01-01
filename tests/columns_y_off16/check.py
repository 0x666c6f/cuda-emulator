#!/usr/bin/env python3
"""Independent exact IEEE-754 oracle and checker for synthetic
columns::a_pass_with_y_off_a_16_byte_boundary_has_its_bits_too launches.
"""

from __future__ import annotations

import hashlib
import math
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from frozen_byte_compare import MATCH, compare  # noqa: E402

EXPERTS = 12
TOP_K = 10
N_MID = 256
K_LAT = 32
TILE = 16
G_W2 = 8
K_CROWDED = 2
W1_CODES = N_MID * K_LAT // 2  # 4096
W1_SCALES = N_MID              # 256
W2_CODES = K_LAT * N_MID // 2  # 4096
W2_SCALES = K_LAT * G_W2       # 256
W2_BYTES = W2_CODES + W2_SCALES
STRIDE = W1_CODES + W1_SCALES + W2_BYTES  # 8704
RECORDS_BYTES = EXPERTS * STRIDE          # 104448
PROFILES = 32
GUARD = 128
LEFT_GUARD = b"\xd3" * GUARD
RIGHT_GUARD = b"\xc7" * GUARD
FILLS = (0xEE, 0x11)
MASK64 = (1 << 64) - 1

F32 = struct.Struct("<f")
U32 = struct.Struct("<I")
HEADER = struct.Struct("<12I")
_pf, _uf = F32.pack, F32.unpack
_pI, _uI = U32.pack, U32.unpack

# Frozen SHA-256 digests computed from the independent mathematical specification,
# never from emulator output.
FROZEN = {
    "plain_records": "e0f8eac0cbe52ddfdb5cc1464d5c17245b7f172573dab0e4aa4adab3b52c106b",
    "column_records": "324a13396c764de851ab930ddaad186815dcbd8c30e3b566398308248a277303",
    "norm_weight": "13f7e7d2e60791df7556882d90374aa5031a3acc95be1f7fe8eda76f27c4f0ce",
    24: {
        "groups": "15aec5e6801e8492fa97f645e02571148af4d15817bdc9fbc264e1f131f44518",
        "p1_a": "fed20c07c8aadb0c285b3d0e692af80842f21c71995b33b71ad7ed92aff8e0d9",
        "p2_a": "934db45417be11d848df154dbd43144ddc93baac5d8f64c1593873427884d538",
        "p1_routed_h": "5e44da254a5f014eca2927fad803fbdae05890d14e7238590261f822d8759cb7",
        "p1_y": "d063487b75622f50f21e2db7f81d0ab127be4d9017167e28f0b863f6650a972d",
        "p1_out": "06f176912e46d23e02b397bf4958ad47ba4ba4c4f6b06d0c7d3b8fce3e0d1670",
        "p2_routed_h": "8c84e300a00d5db39bc1fe3dd18d981c380c4f8adca88b2d0e0c5fcabe016c54",
        "p2_y": "f17d52ac89aa49140e0c76b58e562d3d8be5b83865d6282fcfe566b64e96f6d7",
        "p2_out": "d7dcf6952f25f9ebaa5db805be9aa49768b2cd0af7b64d6421c6860b868e83d8",
    },
    700: {
        "groups": "835f44c6885a58824bd160e6a37aae0458c456e32372a7850f26dfee9bed841a",
        "p1_a": "5f0cc52163f874e4aa6845855e97bac49e489d13b6673f693d84f1903d2ca8c7",
        "p2_a": "772797ec1a4bbfc3afc649cad3eb107ee1b147192395d41d0b139490c0af6245",
        "p1_routed_h": "3e863f2e94a82afc82113f19bb76d903808a9035c5ca309c502f939f5dae5501",
        "p1_y": "35a429bfaf68a966a0443770852211f881a9064e4da0c51d9f040578a3e945e3",
        "p1_out": "a88689618fdb81fabbbdc41ce04e490e7a9a8aecebdecf6d9cd725dfd01f347f",
        "p2_routed_h": "ca263a7a3840bb5b2857a511b3f614351a44e012ad9706d7fd9f9525e9540572",
        "p2_y": "0951a9dc65268f5b56fde3dd8eb47512cc39248f3626f3d6526d4be1cc66d093",
        "p2_out": "9208fa45ca90dc02086e792eaa3500c4e4628dfaff61842c2aab78139fa1df99",
    },
}

PREDICTED_FAULTS = {
    "drop-last-col": ("p1_y", 2688, 0x52, 0x48),
    "mask-y-align16": ("p1_y_front8", 0, None, 0x9A),
    "wrong-order-700": ("p1_y", 3596, 0xA1, 0xA0),
    "dirty-queue-700": ("p2_h", 1024, 0x00, None),
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def f32(x: float) -> float:
    return _uf(_pf(x))[0]


def u32_of_f32(x: float) -> int:
    return _uI(_pf(x))[0]


def f32_of_u32(u: int) -> float:
    return _uf(_pI(u & 0xFFFFFFFF))[0]


K_NAN = 0x7FFFFFFF
NAN_F32 = f32_of_u32(K_NAN)
EPS = f32(1e-5)


def mul_rn(a: float, b: float) -> float:
    p = a * b
    return NAN_F32 if p != p else _uf(_pf(p))[0]


def add_rn(a: float, b: float) -> float:
    s = a + b
    return NAN_F32 if s != s else _uf(_pf(s))[0]


def half_rn(v: float) -> int:
    u = _uI(_pf(v))[0]
    sign = (u >> 16) & 0x8000
    a = u & 0x7FFFFFFF
    if a > 0x7F800000:
        return 0x7FFF
    if a >= 0x477FF000:
        return sign | 0x7C00
    e = 113 if (a >> 23) < 113 else (a >> 23)
    prod = _uf(_pf(f32_of_u32(a) * f32_of_u32((264 - e) << 23)))[0]
    return (sign | (((e - 113) << 10) + int(round(prod)))) & 0xFFFF


def float_of_half(h: int) -> float:
    h &= 0xFFFF
    sign = (h & 0x8000) << 16
    e = (h >> 10) & 31
    m = h & 1023
    if e == 31:
        return f32_of_u32(K_NAN if m else (sign | 0x7F800000))
    if e == 0:
        return f32_of_u32(sign | u32_of_f32(f32(float(m) * float.fromhex("0x1.0p-24"))))
    return f32_of_u32(sign | ((e + 112) << 23) | (m << 13))


HALF_TO_F32 = [float_of_half(h) for h in range(65536)]


def f32_to_bf16(x: float) -> int:
    b = _uI(_pf(x))[0]
    if (b & 0x7FFFFFFF) > 0x7F800000:
        return ((b >> 16) | 0x0040) & 0xFFFF
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF


def bf16_to_f32(b: int) -> float:
    return f32_of_u32((b & 0xFFFF) << 16)


E2M1_F32 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
E8M0_F32 = tuple(f32_of_u32(0x7FC00000 if e == 255 else ((e << 23) if e else 0x00400000)) for e in range(256))


def splitmix64(i: int) -> int:
    x = (i + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def gen_records() -> bytes:
    r = bytearray(RECORDS_BYTES)
    for i in range(len(r) // 8):
        struct.pack_into("<Q", r, 8 * i, splitmix64(i))
    pcts = (0, 14, 40, 100)
    for e in range(EXPERTS):
        b0 = e * STRIDE
        for row in range(N_MID):
            r[b0 + row * 16] = (r[b0 + row * 16] & 0xF0) | 0x0F
        for i in range(W1_SCALES):
            r[b0 + W1_CODES + i] = 116 + (r[b0 + W1_CODES + i] % 4)
        s2 = b0 + W1_CODES + W1_SCALES + W2_CODES
        for i in range(K_LAT):
            seed = e * 1_000_003 + i
            least = 112 + (splitmix64(seed) % 6)
            if (splitmix64(seed ^ 0xFA5) % 100) < pcts[e % 4]:
                span = 4 + (splitmix64(seed ^ 0x51) % 5)
            else:
                span = splitmix64(seed ^ 0x52) % 4
            ro = s2 + i * G_W2
            for g in range(G_W2):
                r[ro + g] = least + (splitmix64(seed ^ ((g + 1) << 40)) % (span + 1))
            r[ro], r[ro + 1] = least, least + span
    return bytes(r)


def by_column_records(plain: bytes) -> tuple[bytes, tuple[int, int, int, int]]:
    out = bytearray(plain)
    far_total = 0
    crowded_total = 0
    for e in range(EXPERTS):
        w2_off = e * STRIDE + W1_CODES + W1_SCALES
        codes = plain[w2_off : w2_off + W2_CODES]
        exps = plain[w2_off + W2_CODES : w2_off + W2_BYTES]
        tc = bytearray(W2_CODES)
        for row in range(K_LAT):
            for col in range(N_MID):
                nib = (codes[row * 128 + col // 2] >> (4 * (col % 2))) & 0xF
                tc[col * 16 + row // 2] |= nib << (4 * (row % 2))
        ts = bytearray(W2_SCALES)
        for tl in range(K_LAT // TILE):
            part = bytearray(128)
            t_rows = [exps[(tl * TILE + r0) * 8 : (tl * TILE + r0 + 1) * 8] for r0 in range(TILE)]
            spans = [(min(x), max(x) - min(x)) for x in t_rows]
            far = sum(1 for _, sp in spans if sp > 3)
            far_total += far
            if far > K_CROWDED:
                crowded_total += 1
                part[:] = exps[tl * 128 : (tl + 1) * 128]
            else:
                part[64:72] = b"\xff" * 8
                place = 0
                for r0, (x, (least, sp)) in enumerate(zip(t_rows, spans)):
                    if sp > 3:
                        part[32 + r0] = 255
                        part[48 + r0] = place
                        part[72 + place * 8 : 72 + (place + 1) * 8] = x
                        place += 1
                    else:
                        part[32 + r0] = least
                        for g, val in enumerate(x):
                            part[g * 4 + r0 // 4] |= ((val - least) & 3) << (2 * (r0 % 4))
            ts[tl * 128 : (tl + 1) * 128] = part
        out[w2_off : w2_off + W2_CODES] = tc
        out[w2_off + W2_CODES : w2_off + W2_BYTES] = ts
    return bytes(out), (EXPERTS, far_total, crowded_total, 2)


def gen_routes(rows: int) -> tuple[bytes, list[tuple[int, int, int, int]], list[int], list[int]]:
    raw = []
    for t in range(rows):
        cnt = 6 + (splitmix64(t) % 5)
        first = splitmix64(1000 + t) % EXPERTS
        for s in range(cnt):
            w = add_rn(0.05, mul_rn(0.03, float(s)))
            raw.append((t, (first + 5 * s) % EXPERTS, (s * 3 + t) % TOP_K, u32_of_f32(w)))
    raw.sort(key=lambda r: (r[1], r[0], r[2]))
    named: list[int] = []
    for r in raw:
        if not named or named[-1] != r[1]:
            named.append(r[1])
    cap = rows * TOP_K
    words = [0] * (40 + 3 * cap)
    words[0] = len(named)
    counts: list[int] = []
    off = 0
    for gi, e in enumerate(named):
        c = sum(1 for r in raw if r[1] == e)
        counts.append(c)
        words[1 + gi] = e
        words[13 + gi] = off
        words[25 + gi] = c
        off += c
    words[37] = len(raw)
    for i in range(cap):
        if i < len(raw):
            words[40 + i] = raw[i][0]
            words[40 + cap + i] = raw[i][2]
            words[40 + 2 * cap + i] = raw[i][3]
        else:
            words[40 + i] = 0xFFFFFFFF
            words[40 + cap + i] = 0xFFFFFFFF
            words[40 + 2 * cap + i] = 0
    return struct.pack(f"<{len(words)}I", *words), raw, named, counts


def gen_nw() -> tuple[bytes, list[float]]:
    vals = [f32_to_bf16(add_rn(0.8, mul_rn(float(j % 7), 0.05))) for j in range(K_LAT)]
    return struct.pack(f"<{K_LAT}H", *vals), [bf16_to_f32(v) for v in vals]


def profile_index(row: int) -> int:
    return (row * 7 + (row >> 4) * 3) % PROFILES


def gen_activations(rows: int, bias: float) -> tuple[bytes, list[tuple[int, ...]]]:
    bank: list[tuple[int, ...]] = []
    for p in range(PROFILES):
        row_u16 = []
        for col in range(K_LAT):
            if col == 0:
                val = f32(bias)
            else:
                idx = p * K_LAT + col
                base = add_rn(f32((splitmix64(313 + idx) % 4001) / 1000.0), -2.0)
                scale = f32(0.5 ** (int(splitmix64(77 + idx) % 18) - 2))
                val = mul_rn(base, scale)
            row_u16.append(half_rn(val))
        bank.append(tuple(row_u16))
    flat: list[int] = []
    for t in range(rows):
        flat.extend(bank[profile_index(t)])
    return struct.pack(f"<{len(flat)}H", *flat), bank


def fp16_exponent(x: float) -> int:
    return max(math.frexp(x)[1] - 1, -14)


def dot16_mma(c: float, a16: tuple[float, ...], b16: tuple[float, ...]) -> float:
    """One element of an FP16 `mma` as a GB10 forms it (tests/mma_gb10/README.md); its sums are exact in Python's integers."""
    terms = [(c, math.frexp(c)[1] - 1)] if c else []
    terms += [(ak * bk, fp16_exponent(ak) + fp16_exponent(bk)) for ak, bk in zip(a16, b16) if ak and bk]
    if not terms:
        return 0.0
    grid = max(e for _, e in terms) - 25
    s = sum(int(math.ldexp(v, -grid)) for v, _ in terms)  # int() cuts toward zero
    low = max(abs(s).bit_length() - 24, 0)
    return math.ldexp((abs(s) >> low << low) * (-1 if s < 0 else 1), grid)


def predecode_experts(plain: bytes):
    w1_rows, w2_rows = [], []
    for e in range(EXPERTS):
        b0 = e * STRIDE
        er1 = []
        for m in range(N_MID):
            vals = [E2M1_F32[(plain[b0 + m * 16 + c // 2] >> (4 * (c % 2))) & 0xF] for c in range(K_LAT)]
            er1.append((tuple(vals[:16]), tuple(vals[16:32]), E8M0_F32[plain[b0 + W1_CODES + m]]))
        w1_rows.append(er1)
        c2_off = b0 + W1_CODES + W1_SCALES
        s2_off = c2_off + W2_CODES
        er2 = []
        for o in range(K_LAT):
            vals = [E2M1_F32[(plain[c2_off + o * 128 + c // 2] >> (4 * (c % 2))) & 0xF] for c in range(N_MID)]
            er2.append(
                tuple(
                    (tuple(vals[32 * g : 32 * g + 16]), tuple(vals[32 * g + 16 : 32 * g + 32]), E8M0_F32[plain[s2_off + o * 8 + g]])
                    for g in range(G_W2)
                )
            )
        w2_rows.append(er2)
    return w1_rows, w2_rows


def eval_pass(
    rows: int,
    bank: list[tuple[int, ...]],
    raw_routes: list[tuple[int, int, int, int]],
    w1_rows,
    w2_rows,
    nw_f32: list[float],
    order_mode: str,
    fill_byte: int,
    skip_w1_item0: bool = False,
    drop_col255: bool = False,
) -> tuple[bytes, dict[int, bytes], bytes, bytes]:
    cache: dict[tuple[int, int], tuple[bytes, tuple[float, ...]]] = {}
    for p in range(PROFILES):
        xf = [HALF_TO_F32[h] for h in bank[p]]
        xf0, xf1 = tuple(xf[:16]), tuple(xf[16:32])
        for e in range(EXPERTS):
            h_u16 = []
            for a0, a1, sc1 in w1_rows[e]:
                c = dot16_mma(dot16_mma(0.0, a0, xf0), a1, xf1)
                v = mul_rn(sc1, c)
                u = min(max(v, 0.0), 16.0) if v > 0.0 else 0.0
                h_u16.append(half_rn(mul_rn(mul_rn(u, u), 0.25)))
            hf = [HALF_TO_F32[h] for h in h_u16]
            if drop_col255:
                hf[255] = 0.0
            hf_pairs = [(tuple(hf[32 * g : 32 * g + 16]), tuple(hf[32 * g + 16 : 32 * g + 32])) for g in range(G_W2)]
            y_unw = []
            for o_groups in w2_rows[e]:
                gs = []
                for g in range(G_W2):
                    a0, a1, sc2 = o_groups[g]
                    b0, b1 = hf_pairs[g]
                    c = dot16_mma(dot16_mma(0.0, a0, b0), a1, b1)
                    gs.append(mul_rn(sc2, c))
                if order_mode == "O_LINE":
                    v = add_rn(
                        add_rn(add_rn(gs[0], gs[1]), add_rn(gs[4], gs[5])),
                        add_rn(add_rn(gs[2], gs[3]), add_rn(gs[6], gs[7])),
                    )
                else:
                    t0 = add_rn(gs[0], gs[1])
                    t1 = add_rn(gs[2], gs[3])
                    t2 = add_rn(gs[4], gs[5])
                    t3 = add_rn(gs[6], gs[7])
                    v = add_rn(add_rn(add_rn(t0, t1), t2), t3)
                y_unw.append(v)
            cache[(p, e)] = (struct.pack(f"<{N_MID}H", *h_u16), tuple(y_unw))

    h_by_fill: dict[int, bytearray] = {
        fb: bytearray([fb]) * (rows * TOP_K * N_MID * 2) for fb in FILLS
    }
    routed_slots: list[tuple[tuple[int, int], bytes]] = []
    y_vals = [[0.0] * K_LAT for _ in range(rows * TOP_K)]

    first_e = raw_routes[0][1]
    c0_cnt = sum(1 for r in raw_routes if r[1] == first_e)

    for ent_idx, (t, e, s, w_bits) in enumerate(raw_routes):
        slot_idx = t * TOP_K + s
        p = profile_index(t)
        h_bytes, y_unw = cache[(p, e)]
        routed_slots.append(((t, s), h_bytes))
        h_off = slot_idx * N_MID * 2
        for fb, h_buf in h_by_fill.items():
            h_buf[h_off : h_off + N_MID * 2] = h_bytes
            if skip_w1_item0 and ent_idx < min(8, c0_cnt):
                h_buf[h_off : h_off + 32] = bytes([fb]) * 32

        if skip_w1_item0 and ent_idx < min(8, c0_cnt):
            fill_u16 = fill_byte | (fill_byte << 8)
            hf_mod = [HALF_TO_F32[fill_u16]] * 16 + [
                HALF_TO_F32[u] for (u,) in struct.Struct("<H").iter_unpack(h_bytes[32:])
            ]
            hf_pairs = [(tuple(hf_mod[32 * g : 32 * g + 16]), tuple(hf_mod[32 * g + 16 : 32 * g + 32])) for g in range(G_W2)]
            mod_y = []
            for o_groups in w2_rows[e]:
                gs = []
                for g in range(G_W2):
                    a0, a1, sc2 = o_groups[g]
                    b0, b1 = hf_pairs[g]
                    gs.append(mul_rn(sc2, dot16_mma(dot16_mma(0.0, a0, b0), a1, b1)))
                t0 = add_rn(gs[0], gs[1])
                t1 = add_rn(gs[2], gs[3])
                t2 = add_rn(gs[4], gs[5])
                t3 = add_rn(gs[6], gs[7])
                mod_y.append(add_rn(add_rn(add_rn(t0, t1), t2), t3))
            y_unw = tuple(mod_y)

        wgt = f32_of_u32(w_bits)
        y_vals[slot_idx] = [mul_rn(mul_rn(v, wgt), 4.0) for v in y_unw]

    routed_slots.sort(key=lambda item: item[0])
    routed_h_bytes = b"".join(b for _, b in routed_slots)
    y_bytes = b"".join(struct.pack(f"<{K_LAT}f", *yv) for yv in y_vals)

    out_u16 = []
    for t in range(rows):
        acc = [0.0] * K_LAT
        for s in range(TOP_K):
            yv = y_vals[t * TOP_K + s]
            for j in range(K_LAT):
                acc[j] = add_rn(acc[j], yv[j])
        sq = [mul_rn(acc[j], acc[j]) for j in range(K_LAT)]
        s1 = [add_rn(sq[i], sq[i + 16]) for i in range(16)]
        s2 = [add_rn(s1[i], s1[i + 8]) for i in range(8)]
        s3 = [add_rn(s2[i], s2[i + 4]) for i in range(4)]
        s4 = [add_rn(s3[i], s3[i + 2]) for i in range(2)]
        tot = add_rn(s4[0], s4[1])
        inv_rms = f32(1.0 / f32(math.sqrt(add_rn(mul_rn(tot, 0.03125), EPS))))
        for j in range(K_LAT):
            out_u16.append(f32_to_bf16(mul_rn(mul_rn(acc[j], inv_rms), nw_f32[j])))
    out_bytes = struct.pack(f"<{len(out_u16)}H", *out_u16)
    return routed_h_bytes, {fb: bytes(hb) for fb, hb in h_by_fill.items()}, y_bytes, out_bytes


def wrap_input(payload: bytes) -> bytes:
    return LEFT_GUARD + payload + RIGHT_GUARD


def build_oracle_bundle(sizes=(24, 700)):
    plain_rec = gen_records()
    col_rec, col_stats = by_column_records(plain_rec)
    nw_bytes, nw_f32 = gen_nw()
    if (sha(plain_rec), sha(col_rec), sha(nw_bytes)) != (
        FROZEN["plain_records"],
        FROZEN["column_records"],
        FROZEN["norm_weight"],
    ):
        raise ValueError("top-level record or norm-weight digest mismatch against FROZEN")
    if col_stats != (12, 142, 12, 2):
        raise ValueError(f"unexpected column stats {col_stats}")

    w1_rows, w2_rows = predecode_experts(plain_rec)
    cases = {}
    for rows in sizes:
        grp_b, raw, _, counts = gen_routes(rows)
        a1_b, bank1 = gen_activations(rows, 2.5)
        a2_b, bank2 = gen_activations(rows, 0.0)
        ord_m = "O_LINE" if rows <= 32 else "O_TILE"
        rh1, h1_map, y1, out1 = eval_pass(rows, bank1, raw, w1_rows, w2_rows, nw_f32, ord_m, 0xEE)
        rh2, h2_map, y2, out2 = eval_pass(rows, bank2, raw, w1_rows, w2_rows, nw_f32, ord_m, 0xEE)

        pins = FROZEN[rows]
        got_pins = {
            "groups": sha(grp_b),
            "p1_a": sha(a1_b),
            "p2_a": sha(a2_b),
            "p1_routed_h": sha(rh1),
            "p1_y": sha(y1),
            "p1_out": sha(out1),
            "p2_routed_h": sha(rh2),
            "p2_y": sha(y2),
            "p2_out": sha(out2),
        }
        if got_pins != pins:
            raise ValueError(f"rows={rows} oracle digest mismatch: {got_pins} != {pins}")

        if rows <= 32:
            q_p1 = (0, len(raw) * 2 + 4)
            q_p2 = (0, len(raw) * 2 + 4)
        else:
            gemm_items = sum(((c + 7) // 8) * 2 for c in counts)
            q_p1 = (0, 0)
            q_p2 = (0, gemm_items + 4)

        stdin_blob = (
            wrap_input(plain_rec)
            + wrap_input(a1_b)
            + wrap_input(grp_b)
            + wrap_input(a2_b)
            + wrap_input(grp_b)
            + wrap_input(nw_bytes)
        )
        cases[rows] = {
            "stdin": stdin_blob,
            "raw_routes": raw,
            "bank1": bank1,
            "bank2": bank2,
            "rh1": rh1,
            "h1_map": h1_map,
            "y1": y1,
            "out1": out1,
            "rh2": rh2,
            "h2_map": h2_map,
            "y2": y2,
            "out2": out2,
            "q_p1": q_p1,
            "q_p2": q_p2,
        }

    # Verify predicted fault offsets and byte values purely from the oracle definition.
    _, _, y1_drop, _ = eval_pass(24, cases[24]["bank1"], cases[24]["raw_routes"], w1_rows, w2_rows, nw_f32, "O_LINE", 0xEE, drop_col255=True)
    d_idx = next(i for i, (a, b) in enumerate(zip(cases[24]["y1"], y1_drop)) if a != b)
    if ("p1_y", d_idx, cases[24]["y1"][d_idx], y1_drop[d_idx]) != PREDICTED_FAULTS["drop-last-col"]:
        raise ValueError("drop-last-col prediction drift")

    if cases[24]["y1"][0] != PREDICTED_FAULTS["mask-y-align16"][3]:
        raise ValueError("mask-y-align16 prediction drift")

    if 700 in cases:
        _, _, y1_bad_ord, _ = eval_pass(700, cases[700]["bank1"], cases[700]["raw_routes"], w1_rows, w2_rows, nw_f32, "O_LINE", 0xEE)
        o_idx = next(i for i, (a, b) in enumerate(zip(cases[700]["y1"], y1_bad_ord)) if a != b)
        if ("p1_y", o_idx, cases[700]["y1"][o_idx], y1_bad_ord[o_idx]) != PREDICTED_FAULTS["wrong-order-700"]:
            raise ValueError("wrong-order-700 prediction drift")

        _, h2_dirty_map, _, _ = eval_pass(700, cases[700]["bank2"], cases[700]["raw_routes"], w1_rows, w2_rows, nw_f32, "O_TILE", 0xEE, skip_w1_item0=True)
        q_idx = next(i for i, (a, b) in enumerate(zip(cases[700]["h2_map"][0xEE], h2_dirty_map[0xEE])) if a != b)
        if ("p2_h", q_idx, cases[700]["h2_map"][0xEE][q_idx], None) != PREDICTED_FAULTS["dirty-queue-700"]:
            raise ValueError("dirty-queue-700 prediction drift")

    return col_rec, cases


def unpack_capture(data: bytes, rows: int, use_columns: bool) -> dict:
    h_bytes = rows * TOP_K * N_MID * 2
    y_bytes = rows * TOP_K * K_LAT * 4
    out_bytes = rows * K_LAT * 2

    pos = 0
    hdr = HEADER.unpack_from(data, pos)
    pos += HEADER.size
    parsed: dict = {
        "status": hdr[0],
        "stats": hdr[1:5],
        "probe": hdr[5:8],
        "q_p1": hdr[8:10],
        "q_p2": hdr[10:12],
    }
    if use_columns:
        parsed["col_rec_left"] = data[pos : pos + GUARD]
        parsed["col_rec"] = data[pos + GUARD : pos + GUARD + RECORDS_BYTES]
        parsed["col_rec_right"] = data[pos + GUARD + RECORDS_BYTES : pos + 2 * GUARD + RECORDS_BYTES]
        pos += 2 * GUARD + RECORDS_BYTES

    def take_guarded(name: str, inner: int) -> None:
        nonlocal pos
        parsed[f"{name}_left"] = data[pos : pos + GUARD]
        parsed[name] = data[pos + GUARD : pos + GUARD + inner]
        parsed[f"{name}_right"] = data[pos + GUARD + inner : pos + 2 * GUARD + inner]
        pos += 2 * GUARD + inner

    take_guarded("p1_h", h_bytes)
    take_guarded("p1_y_raw", y_bytes + 16)
    parsed["p1_y_front8"] = parsed["p1_y_raw"][:8]
    parsed["p1_y"] = parsed["p1_y_raw"][8 : 8 + y_bytes]
    parsed["p1_y_back8"] = parsed["p1_y_raw"][8 + y_bytes :]
    take_guarded("p1_out", out_bytes)

    take_guarded("p2_h", h_bytes)
    take_guarded("p2_y", y_bytes)
    take_guarded("p2_out", out_bytes)

    if pos != len(data):
        raise ValueError(f"capture length mismatch: consumed {pos} of {len(data)}")
    return parsed


def extract_routed_h(h_buf: bytes, raw_routes: list[tuple[int, int, int, int]]) -> bytes:
    slots = sorted((t, s) for t, _, s, _ in raw_routes)
    return b"".join(h_buf[(t * TOP_K + s) * N_MID * 2 : (t * TOP_K + s + 1) * N_MID * 2] for t, s in slots)


def expected_trace(rows: int, pass_kind: str, use_columns: bool) -> bytes:
    lines: list[str] = []
    if use_columns:
        lines.append("reorder_count grid=24,1,1 block=32,1,1 smem=256")
        lines.append("reorder_write grid=24,1,1 block=32,1,1 smem=256")
    if pass_kind == "misaligned4":
        lines.append("p1 refuse y_mod16=4")
        return ("\n".join(lines) + "\n").encode()
    if rows <= 32:
        lines.append("p1 w1_queued grid=4,1,1 block=32,1,1 smem=256 y_mod16=8")
        lines.append(
            "p1 w2_columns_line grid=4,1,1 block=32,1,1 smem=2048 queue=1"
            if use_columns
            else "p1 w2_row_line grid=4,1,1 block=32,1,1 smem=8192 queue=1"
        )
        lines.append(f"p1 reduce grid={rows},1,1 block=32,1,1 smem=64")
        lines.append("p2 w1_queued grid=4,1,1 block=32,1,1 smem=256 y_mod16=0")
        lines.append(
            "p2 w2_columns_line grid=4,1,1 block=32,1,1 smem=2048 queue=1"
            if use_columns
            else "p2 w2_row_line grid=4,1,1 block=32,1,1 smem=8192 queue=1"
        )
        lines.append(f"p2 reduce grid={rows},1,1 block=32,1,1 smem=64")
    else:
        lines.append("p1 w1_unqueued grid=8,1,1 block=32,1,1 smem=256 y_mod16=8")
        lines.append(
            "p1 w2_columns_tile grid=8,1,1 block=32,1,1 smem=2048 queue=0"
            if use_columns
            else "p1 w2_row_tile grid=8,1,1 block=32,1,1 smem=8192 queue=0"
        )
        lines.append(f"p1 reduce grid={rows},1,1 block=32,1,1 smem=64")
        lines.append("p2 w1_queued_gemm grid=4,1,1 block=32,1,1 smem=256 y_mod16=0")
        lines.append(
            "p2 w2_columns_gemm grid=4,1,1 block=32,1,1 smem=12288 queue=1"
            if use_columns
            else "p2 w2_row_gemm grid=4,1,1 block=32,1,1 smem=8192 queue=1"
        )
        lines.append(f"p2 reduce grid={rows},1,1 block=32,1,1 smem=64")
    return ("\n".join(lines) + "\n").encode()


def run_child(binary: Path, rows: int, pass_kind: str, backend: str, mode: str, fill: int, stdin_blob: bytes):
    proc = subprocess.run(
        [str(binary), str(rows), pass_kind, backend, mode, str(fill)],
        input=stdin_blob,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        timeout=120,
    )
    return unpack_capture(proc.stdout, rows, backend == "columns"), proc.stderr


def check_guards_clean(cap: dict, fill: int, use_columns: bool, mask_front8_ok: bool = True) -> None:
    fb = bytes([fill]) * GUARD
    f8 = bytes([fill]) * 8
    if use_columns:
        if cap["col_rec_left"] != LEFT_GUARD or cap["col_rec_right"] != RIGHT_GUARD:
            raise ValueError("reordered record guards altered")
    for name in ("p1_h", "p1_y_raw", "p1_out", "p2_h", "p2_y", "p2_out"):
        if cap[f"{name}_left"] != fb or cap[f"{name}_right"] != fb:
            raise ValueError(f"{name} 128-byte guard altered")
    if mask_front8_ok and cap["p1_y_front8"] != f8:
        raise ValueError("p1_y 8-byte front alignment guard altered")
    if cap["p1_y_back8"] != f8:
        raise ValueError("p1_y 8-byte back alignment guard altered")


def first_diff_byte(want: bytes, got: bytes) -> tuple[int, int, int] | None:
    if want == got:
        return None
    if len(want) != len(got):
        raise ValueError(f"unexpected length change {len(want)} vs {len(got)}")
    i = next(idx for idx, (a, b) in enumerate(zip(want, got)) if a != b)
    return i, want[i], got[i]


def run_all(binary: Path, sizes=(24, 700)) -> None:
    col_rec, cases = build_oracle_bundle(sizes)
    for rows in sizes:
        case = cases[rows]
        pins = FROZEN[rows]
        for backend in ("plain", "columns"):
            use_col = backend == "columns"
            runs = {}
            for fill in FILLS:
                cap, trace = run_child(binary, rows, "sequence", backend, "clean", fill, case["stdin"])
                if trace != expected_trace(rows, "sequence", use_col):
                    raise ValueError(f"rows={rows} {backend} unexpected trace:\n{trace.decode(errors='replace')}")
                if cap["status"] != 0:
                    raise ValueError(f"rows={rows} {backend} unexpected status {cap['status']}")
                want_stats = (12, 142, 12, 2) if use_col else (0, 0, 0, 0)
                want_probe = (142, 12, 0) if use_col else (0, 0, 0)
                if cap["stats"] != want_stats or cap["probe"] != want_probe:
                    raise ValueError(f"rows={rows} {backend} stats/probe mismatch: {cap['stats']} {cap['probe']}")
                if cap["q_p1"] != case["q_p1"] or cap["q_p2"] != case["q_p2"]:
                    raise ValueError(f"rows={rows} {backend} queue mismatch: {cap['q_p1']} {cap['q_p2']}")
                check_guards_clean(cap, fill, use_col)
                if cap["p1_h"] != case["h1_map"][fill] or cap["p2_h"] != case["h2_map"][fill]:
                    raise ValueError(f"rows={rows} {backend} fill=0x{fill:02x} full h mismatch")
                runs[fill] = cap

            if use_col:
                st, rep = compare(col_rec, FROZEN["column_records"], runs[0xEE]["col_rec"], runs[0x11]["col_rec"])
                if st != MATCH:
                    raise ValueError(f"rows={rows} column_records mismatch: {rep}")

            streams = (
                ("p1_routed_h", case["rh1"], extract_routed_h(runs[0xEE]["p1_h"], case["raw_routes"]), extract_routed_h(runs[0x11]["p1_h"], case["raw_routes"])),
                ("p1_y", case["y1"], runs[0xEE]["p1_y"], runs[0x11]["p1_y"]),
                ("p1_out", case["out1"], runs[0xEE]["p1_out"], runs[0x11]["p1_out"]),
                ("p2_routed_h", case["rh2"], extract_routed_h(runs[0xEE]["p2_h"], case["raw_routes"]), extract_routed_h(runs[0x11]["p2_h"], case["raw_routes"])),
                ("p2_y", case["y2"], runs[0xEE]["p2_y"], runs[0x11]["p2_y"]),
                ("p2_out", case["out2"], runs[0xEE]["p2_out"], runs[0x11]["p2_out"]),
            )
            for sname, want_b, run_a, run_b in streams:
                st, rep = compare(want_b, pins[sname], run_a, run_b)
                if st != MATCH:
                    raise ValueError(f"rows={rows} {backend} {sname} mismatch: {rep}")
            print(f"rows={rows} {backend} MATCH (dual-fill 0xEE/0x11, y_off16=+8 -> aligned after)")

    # Refusal control: y at +4 (not 8-byte aligned) must fail closed with status 2 and zero writes.
    cap_ref, trace_ref = run_child(binary, 24, "misaligned4", "columns", "clean", 0xEE, cases[24]["stdin"])
    if trace_ref != expected_trace(24, "misaligned4", True) or cap_ref["status"] != 2:
        raise ValueError(f"misaligned4 refusal failed: status={cap_ref['status']} trace={trace_ref!r}")
    check_guards_clean(cap_ref, 0xEE, True)
    if any(b != 0xEE for name in ("p1_h", "p1_y", "p1_out", "p2_h", "p2_y", "p2_out") for b in cap_ref[name]):
        raise ValueError("misaligned4 refusal wrote into output buffers")
    print("refusal misaligned4 (y_mod16=4) REJECTED with status=2 and untouched buffers")

    # Predicted-byte fault controls across both fills.
    fault_runs = (
        (24, "drop-last-col"),
        (24, "mask-y-align16"),
        (700, "wrong-order-700"),
        (700, "dirty-queue-700"),
    )
    for rows, mode in fault_runs:
        if rows not in cases:
            continue
        case = cases[rows]
        stream_name, want_idx, want_exp, want_got = PREDICTED_FAULTS[mode]
        for fill in FILLS:
            cap, trace = run_child(binary, rows, "sequence", "columns", mode, fill, case["stdin"])
            if trace != expected_trace(rows, "sequence", True) or cap["status"] != 0:
                raise ValueError(f"{mode} unexpected trace or status")
            check_guards_clean(cap, fill, True, mask_front8_ok=(mode != "mask-y-align16"))
            if mode == "mask-y-align16":
                diff = first_diff_byte(bytes([fill]) * 8, cap["p1_y_front8"])
                expected_tuple = (0, fill, want_got)
            elif mode == "dirty-queue-700":
                if cap["p1_h"] != case["h1_map"][fill] or cap["p1_y"] != case["y1"] or cap["p1_out"] != case["out1"]:
                    raise ValueError("dirty-queue-700 unexpectedly altered Pass 1")
                diff = first_diff_byte(case["h2_map"][fill], cap["p2_h"])
                expected_tuple = (want_idx, want_exp, fill)
            else:
                if cap["p1_h"] != case["h1_map"][fill]:
                    raise ValueError(f"{mode} unexpectedly altered p1_h")
                diff = first_diff_byte(case["y1"], cap["p1_y"])
                expected_tuple = (want_idx, want_exp, want_got)
            if diff != expected_tuple:
                raise ValueError(f"{mode} fill=0x{fill:02x} mismatch: got {diff}, predicted {expected_tuple}")
        print(f"fault {mode} (rows={rows}) CAUGHT at {stream_name}[byte {want_idx}]")

    print("columns::a_pass_with_y_off_a_16_byte_boundary_has_its_bits_too synthetic CPU checks passed")


def main() -> int:
    if sys.byteorder != "little":
        raise SystemExit("fixture requires a little-endian host")
    if sys.argv[1:] == ["--check-oracle"]:
        build_oracle_bundle()
        print("ORACLE_SELF_CHECK_PASS: all 21 frozen digests and 4 predicted fault offsets verified")
        return 0
    if len(sys.argv) != 2 and sys.argv[2:] != ["--short"]:
        sys.stderr.write("usage: python3 check.py (--check-oracle | LAUNCH_BINARY [--short])\n")
        return 2
    run_all(Path(sys.argv[1]).resolve(strict=True), (24,) if sys.argv[2:] else (24, 700))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
