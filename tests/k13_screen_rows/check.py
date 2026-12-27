#!/usr/bin/env python3
"""Run Sparkplug's K13 screen and rescore for every tile width on the CPU emulator.

  check.py SPARKPLUG_ROOT [--falsify | --link-gate] [compiler argument ...]

Without an option: every case, twice filled, with three seeds, against bytes computed here from the definition, and
two routes that have to be refused. --falsify also builds broken copies and checks that each is wrong where predicted.
--link-gate builds without the refusals for the launchers of K03 and L1: exit 4 while exactly some of them are missing, 1
when anything else is wrong, 0 when K13 links. Other arguments go to the compiler; the gate takes objects.
README.md says what this does and does not show.
"""
import hashlib
import random
import re
import struct
import subprocess
import sys
import tempfile
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from frozen_byte_compare import MATCH, compare  # noqa: E402

CUDA = "crates/sparkplug-cuda/"
SOURCES = {
    CUDA + "kernels/k13_head.cu": "d6021ed55c42f3321c19192053510aa88009645278ea68eb01e00abe48ffcdb5",
    CUDA + "kernels/k13_screen.cu": "17bb93ca61ec2149691b82428ebf91e4ec80dd18158c68dd36ae19ddefb737d5",
    CUDA + "kernels/head_rescore.cuh": "c7734fb571a7f860e1984fc52021c4c5bd82007042eb685a48cb142ed877dd95",
    CUDA + "kernels/argmax.cuh": "6fdefda999b1ac64b70ebae0cbb8457a08d4297c299762ca6e1f5eeb02125bfa",
    CUDA + "kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    CUDA + "kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    CUDA + "include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    CUDA + "include/sparkplug_m2.h": "8c915a54c484ee54d3d300a554426ccceb38d25b698c5c1a05e677eaa18e1f37",
    CUDA + "shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
}
# g++ has no <<<...>>>: the two launches that use it, as spk_launch in a copy. Nothing else of the consumer changes.
CHEVRONS = {
    "    k_rescore_u4<<<grid, 32u * (rp.ks > 4u ? rp.ks : 4u), 0, spk_stream(rt)>>>(rp);\n":
        "    spk_launch(rt, k_rescore_u4, grid, 32u * (rp.ks > 4u ? rp.ks : 4u), 0, rp);\n",
    "  k_rescore_mma<<<grid, 32u * (ks > 4u ? ks : 4u), 0, spk_stream(rt)>>>(rp);\n":
        "  spk_launch(rt, k_rescore_mma, grid, 32u * (ks > 4u ? ks : 4u), 0, rp);\n",
}
FROZEN = {
    "inputs": "7dfe53f7ccd9a6f3231e50705ef8e63a271f87437e8fabec06d0fc4a51ccbd9f",
    0xEE: "f32260f5e96a623ef432e4ab9eab854dd1a111c7f9bec933307df117aa0a12af",
    0x11: "e09613cdec3c82dc5d65bd1e4cea0fd364e1229324b443f1828f3384d6a71d54",
}
FILLS, SEEDS, GUARD = (0xEE, 0x11), (1, 2, 3), 128  # GUARD: words on each side of a buffer
SCREEN, RESCORE, FULL = 1, 2, 4  # SpkHeadArgs.ops
UNSUPPORTED, INVALID = 2, 4  # SpkStatus
OVERFLOW, NUMERIC_FAULT = 1, 4  # flags_out
NAN, INF = float("nan"), float("inf")
NAN_BYTES = b"\0\0\xc0\x7f"


def bf16(value):
    return struct.unpack("<H", struct.pack("<f", value)[2:])[0]


def from_bf16(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def from_fp16(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def fp32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def words(data):
    return array("I", data)


class Head:
    """`kinds` different tiles of 16 rows, random in their packed form and read back here by the layouts' definition
    (sparkplug-core/src/layouts.rs), and `order`, which of them each tile of the head is."""

    def __init__(self, seed, d, kinds, order=None, loud=None, nan_param=None, nan_scale=None):
        rng = random.Random(seed)
        self.d, self.order = d, list(range(kinds)) if order is None else order
        groups = d // 64
        self.codes = [array("I", (rng.getrandbits(32) for _ in range(64 * groups))) for _ in range(kinds)]
        self.params, self.int4 = [], []
        for kind in range(kinds):
            params = array("I")
            for g in range(groups):
                for row in range(16):
                    # A step of 2^-7 to 2^-4 and an offset below 2^-3, of either sign; `loud` tiles have 8 times that.
                    step, offset = ((rng.getrandbits(1) << 15) | ((e + rng.randrange(3)) << 10) | rng.getrandbits(10) for e in (8, 9))
                    if kind == loud:
                        step, offset = step + (3 << 10), offset + (3 << 10)
                    if nan_param == (kind, row) and g == 1:
                        offset = 0x7E00
                    params.append(step | offset << 16)
            self.params.append(params)
            # INT4: 64 words of codes, 16 scales and 16 zero points for each 32 columns, parts one after the other.
            g32 = d // 32
            scales = array("H", (bf16(rng.randrange(1, 9) / 1024) for _ in range(16 * g32)))
            if nan_scale is not None and nan_scale[0] == kind:
                scales[16 * (g32 - 1) + nan_scale[1]] = 0x7FC0
            tile = (array("I", (rng.getrandbits(32) for _ in range(64 * g32))).tobytes() + scales.tobytes()
                    + b"".join(rng.getrandbits(64).to_bytes(8, "little") for _ in range(g32)))
            self.int4.append(tile.ljust(-(-296 * g32 // 128) * 128, b"\0"))
        self.dense = [self.decode_q2(kind) for kind in range(kinds)]

    def decode_q2(self, kind):
        """[column][row]: the weights fp16(code * step + offset)"""
        out = [[0.0] * 16 for _ in range(self.d)]
        for g in range(self.d // 64):
            values = []
            for row in range(16):
                param = self.params[kind][16 * g + row]
                step, offset = from_fp16(param & 0xFFFF), from_fp16(param >> 16)
                values.append([struct.unpack("<e", struct.pack("<e", fp32(fp32(q * step) + offset)))[0] for q in range(4)])
            for w in range(64):
                word = self.codes[kind][64 * g + w]
                for slot in range(8):
                    row = (w % 32) // 4 + slot // 2 % 2 * 8
                    column = 64 * g + w // 32 * 32 + slot // 4 * 8 + w % 4 * 2 + slot % 2
                    out[column][row] = values[row][word >> 2 * slot & 3]
                    out[column + 16][row] = values[row][word >> 2 * slot + 16 & 3]
        return out

    def approx(self, x):
        """The screen's logits of every kind of tile: the sums in column order from -0.0, each rounded to FP32. A double
        holds a sum of one FP32 and one product before that rounding exactly: the bits of all of them are between 2^-34
        and 2^18."""
        columns = [[w for tile in self.dense for w in tile[c]] for c in range(self.d)]
        acc = array("f", [-0.0] * (16 * len(self.dense)))
        for column, value in zip(columns, x):
            acc = array("f", [a + w * value for a, w in zip(acc, column)])
        return [acc[16 * k:16 * k + 16] for k in range(len(self.dense))]

    def exact(self, row, x):
        """The INT4 logit of a head row, for activations n / 8 and scales n / 1024. Every intermediate of any order is a
        multiple of 1 / 8192 and is checked to stay below 2^24 of those, so it is exact in FP32."""
        tile, r, g32 = self.int4[self.order[row // 16]], row % 16, self.d // 32
        total = size = 0
        for g in range(g32):
            scale = from_bf16(int.from_bytes(tile[256 * g32 + 32 * g + 2 * r:][:2], "little"))
            if scale != scale:
                return NAN
            zero = tile[288 * g32 + 8 * g + r // 2] >> 4 * (r % 2) & 15
            for s in range(2):
                for q in range(4):  # the four lanes that hold row r
                    lane = 4 * (r % 8) + q
                    word = int.from_bytes(tile[4 * ((2 * g + s) * 32 + lane):][:4], "little")
                    for e in range(8):
                        if e // 2 % 2 == r // 8:
                            term = ((word >> 4 * e & 15) - zero) * int(x[32 * g + 16 * s + 2 * q + e % 2 + e // 4 * 8] * 8) * int(scale * 1024)
                            total, size = total + term, size + abs(term)
        assert 4 * size < 1 << 24
        return total / 8192


class Case:
    """One call: `rows` activation rows in entries of `entry_rows`. `screen` is the launch of the screen."""

    def __init__(self, seed, d, kinds, rows, screen, entry_rows=0, cap=1, min_rank=1, margin=0.0, ops=SCREEN | RESCORE, order=None,
                 exact=False, nan_row=None, zero_row=None, rescore=0, status=0, error="", v=None, row_sel=0, entries=None, stride=None,
                 q2_bytes=None, **head):
        self.d, self.rows, self.entry_rows, self.cap, self.min_rank, self.margin = d, rows, entry_rows, cap, min_rank, margin
        self.ops, self.row_sel, self.status, self.error, self.exact = ops, row_sel, status, error, exact
        self.head = Head(seed, d // 64 * 64, kinds, order, **head)
        self.v = 16 * len(self.head.order) if v is None else v
        self.per = entry_rows or rows
        self.entries = rows // self.per if entries is None else entries
        self.flags = [(0x103, 0, 1, 6)[e % 4] for e in range(self.entries)]
        self.stride = -(-296 * (d // 32) // 128) * 128 if stride is None else stride
        self.q2_bytes = self.v * d // 4 if q2_bytes is None else q2_bytes
        rng = random.Random(seed + 1)
        # Exact logits: multiples of 1 / 8 up to 1, 2, 4 or 8. Otherwise any BF16 from 2^-3 to 2^4 of either sign, or less.
        self.x = [[(rng.randrange(-8, 9) << r % 4) / 8 if exact else
                   from_bf16(rng.getrandbits(1) << 15 | (124 - r % 3 + rng.randrange(7)) << 7 | rng.getrandbits(7))
                   for _ in range(d)] for r in range(rows)]
        if zero_row is not None:
            self.x[zero_row] = [0.0] * d
        if nan_row is not None:
            self.x[nan_row][d - 1] = NAN
        self.launches = []
        if not status:
            self.launches.append(screen)
            if ops & RESCORE:
                self.launches += [("C", 16, rows, 1024, 0), ("O", rows, 1, 1024, 0), ("U" if exact else "m", min(cap, 128), rows, rescore, 0)]
            self.solve()

    def solve(self):
        """Per activation row its logits, its candidates and whether there are more; from reference/k13.rs `head`."""
        self.logits, self.chosen, self.stats = [], [], []
        for x in self.x:
            kinds = self.head.approx(x)
            row = array("f")
            for kind in self.head.order:
                row += kinds[kind]
            self.logits.append(row)
            ranked = sorted((i for i in range(self.v) if row[i] == row[i]), key=lambda i: (-row[i], i))
            least = fp32(row[ranked[0]] - self.margin) if ranked else INF
            count = sum(rank < self.min_rank or row[i] >= least for rank, i in enumerate(ranked))
            self.stats.append(count)
            self.chosen.append(ranked[:min(count, self.cap)])

    def inputs(self):
        order, head = self.head.order, self.head
        blobs = [b"".join(head.int4[k] for k in order), b"".join(head.codes[k].tobytes() for k in order),
                 b"".join(head.params[k].tobytes() for k in order), b"".join(struct.pack("<H", bf16(v)) for x in self.x for v in x)]
        return (struct.pack("<6If9I", self.v, self.d, self.rows, self.entry_rows, self.cap, self.min_rank, self.margin, self.ops, self.row_sel,
                            self.stride, self.q2_bytes, self.entries, *map(len, blobs))
                + struct.pack(f"<{self.entries}I", *self.flags) + b"".join(blobs))

    def expected(self, fill):
        """{field: bytes}"""
        blank = bytes([fill])
        approx, flags = [blank * (4 * self.v)] * self.rows, list(self.flags)
        ids, exact, control = (bytearray(blank * size) for size in (4 * self.rows * self.cap, 4 * self.rows * self.cap, 512 * self.entries))
        if not self.status:
            approx = [array("I", (0x7FC00000 if w & 0x7FFFFFFF > 0x7F800000 else w for w in words(row.tobytes()))).tobytes() for row in self.logits]
            flags = [f & ~OVERFLOW for f in flags]
        if not self.status and self.ops & RESCORE:
            for m, chosen in enumerate(self.chosen):
                entry, at = m // self.per, 4 * m * self.cap
                ids[at:at + 4 * len(chosen)] = struct.pack(f"<{len(chosen)}I", *chosen)
                place = 512 * entry + 344 + 4 * (m % self.per)
                control[place:place + 4] = struct.pack("<I", len(chosen))
                values = [self.head.exact(i, self.x[m]) for i in chosen] if self.exact else []
                exact[at:at + 4 * len(values)] = b"".join(NAN_BYTES if v != v else struct.pack("<f", v) for v in values)
                if any(v != v for v in self.logits[m]) or any(v != v for v in values):
                    flags[entry] |= NUMERIC_FAULT
                if self.stats[m] > self.cap:
                    flags[entry] |= OVERFLOW
        for entry, value in enumerate(flags):
            control[512 * entry + 332:512 * entry + 336] = struct.pack("<I", value)
        log = [(ord(name), *rest) for name, *rest in self.launches] + [(0,) * 5] * (4 - len(self.launches))
        edge = blank * (4 * GUARD)
        return {
            "status": struct.pack("<I", self.status),
            "error": self.error.encode().ljust(96, b"\0"),
            "launches": struct.pack("<21I", len(self.launches), *(w for launch in log for w in launch)),
            "approx": edge + b"".join(approx) + edge,
            "ids": edge + bytes(ids) + edge,
            "logits": edge + bytes(exact) + edge,
            "ctl": edge + bytes(control) + edge,
            "scratch": edge + edge,
        }


ROUNDS = random.Random(7)
SMALL = dict(seed=90, d=64, kinds=1, screen=None, status=INVALID)
CASES = {
    # k_head_screen_rows<8, 12, 16, 24, 32>, exact logits where D is a multiple of 512.
    "6 rows, exact": Case(1, 512, 25, 6, ("R", 4, 1, 384, 16768), entry_rows=3, cap=150, min_rank=6, margin=4.0, exact=True, rescore=128,
                          nan_scale=(2, 8)),
    "8 rows, odd groups, screen alone": Case(2, 192, 17, 8, ("R", 3, 1, 384, 6528), ops=SCREEN),
    "8 rows, two windows, screen alone": Case(3, 4096, 1, 8, ("R", 1, 1, 384, 65920), entry_rows=4, ops=SCREEN),
    "9 of 12 rows, one NaN": Case(4, 192, 25, 9, ("R", 4, 1, 384, 9792), entry_rows=3, cap=20, min_rank=3, margin=1.0, nan_row=4, rescore=128),
    "15 of 16 rows, NaN parameter": Case(5, 128, 25, 15, ("R", 4, 1, 384, 8960), entry_rows=5, cap=12, min_rank=0, margin=1.0, rescore=128,
                                         nan_param=(6, 11)),
    "18 of 24 rows, two rounds": Case(6, 64, 9, 18, ("R", 48, 1, 256, 6912), entry_rows=6, cap=100, min_rank=2, margin=0.25, rescore=128,
                                      order=[ROUNDS.randrange(8) for _ in range(3072)] + [8], loud=8, zero_row=7),
    "25 of 32 rows": Case(7, 64, 49, 25, ("R", 7, 1, 256, 9216), entry_rows=5, cap=16, min_rank=0, margin=1.0, rescore=128),
    "32 rows, two windows, exact": Case(8, 1024, 10, 32, ("R", 2, 1, 256, 66560), entry_rows=8, cap=24, min_rank=4, margin=3.0, exact=True,
                                        rescore=256),
    "16 entries, uneven windows": Case(9, 832, 9, 32, ("R", 2, 1, 256, 58368), entry_rows=2, cap=30, min_rank=200, margin=0.0, rescore=256),
    # k_head_screen<1, 3, 4>, in two blocks.
    "1 row": Case(10, 64, 61, 1, ("S", 2, 1, 480, 256), cap=32, min_rank=8, margin=0.25, rescore=128),
    "3 rows, 3 entries": Case(11, 192, 61, 3, ("S", 2, 1, 480, 3072), entry_rows=1, cap=32, min_rank=1, margin=1.0, rescore=128),
    "4 rows": Case(12, 128, 61, 4, ("S", 2, 1, 480, 2048), entry_rows=2, cap=8, min_rank=8, margin=0.0, rescore=128),
    # Refusals of the shapes above.
    "33 rows": Case(**SMALL, rows=33, entry_rows=3, error="K13 screen: 33 rows, 3 per entry (up to 32, 8 per entry)"),
    "9 rows in an entry": Case(**SMALL, rows=9, error="K13 screen: 9 rows, 0 per entry (up to 32, 8 per entry)"),
    "part of an entry": Case(**SMALL, rows=10, entry_rows=4, entries=3, error="K13 screen: 10 rows, 4 per entry (up to 32, 8 per entry)"),
    "17 entries": Case(**SMALL, rows=17, entry_rows=1, error="K13 screen: 17 rows, 1 per entry (up to 32, 8 per entry)"),
    "rows not in 16s": Case(**SMALL, rows=5, v=24, q2_bytes=384, error="K13 screen: head [24 x 64] (rows in 16s up to 1049280, columns in 64s up to 4096)"),
    "columns not in 64s": Case(**{**SMALL, "d": 96}, rows=5, error="K13 screen: head [16 x 96] (rows in 16s up to 1049280, columns in 64s up to 4096)"),
    "too many columns": Case(**{**SMALL, "d": 4160}, rows=5, error="K13 screen: head [16 x 4160] (rows in 16s up to 1049280, columns in 64s up to 4096)"),
    "another tile stride": Case(**SMALL, rows=5, stride=592, error="K13 screen: the head tensor does not match its shape"),
    "short codes": Case(**SMALL, rows=5, q2_bytes=255, error="K13 screen: the Q2 tensors do not match the head's shape"),
}

ROWS_CASES = [name for name, c in CASES.items() if c.launches and c.launches[0][0] == "R"]
# Each fault: file, text, replacement, and for each case it breaks the first wrong word and what it holds, or the field
# alone where that depends on the data. A text instead: the emulator stops the run, saying so.
FAULTS = {
    "halves of a word of x swapped": ("k13_screen.cu", "__uint_as_float(v[a] << 16)", "__uint_as_float(v[a] & 0xFFFF0000u)",
                                      {name: "approx" for name in ROWS_CASES}),
    "every window stages the first": ("k13_screen.cu", "row_at(p.x, p.x_stride, m) + c0)", "row_at(p.x, p.x_stride, m))",
                                      {"8 rows, two windows, screen alone": "approx", "32 rows, two windows, exact": "approx",
                                       "16 entries, uneven windows": "approx"}),
    "second round takes the first one's tiles": ("k13_screen.cu", "busy = open_round(r + 1u)", "busy = open_round(r)",
                                                 {"18 of 24 rows, two rounds": "approx"}),
    "maxima of the second round not read": ("k13_screen.cu", "parts = blocks * p.rounds;", "parts = blocks;",
                                            {"18 of 24 rows, two rounds": "ids"}),
    "odd group with the even one's parameters": ("k13_screen.cu", "odd ? par[t][2] : par[t][0]", "par[t][0]",
                                                 {name: "approx" for name in ROWS_CASES if CASES[name].rows <= 8}),
    "parameters past the last group": ("k13_screen.cu", "if (g + (j >> 2) < p.groups) nl[t]", "nl[t]", "an __ldg of what is no weight"),
    "fourth row with the other tile row's weight": ("k13_screen.cu", "a1[R - 1] = fmaf(w1, xv.w, a1[R - 1]);",
                                                    "a1[R - 1] = fmaf(w0, xv.w, a1[R - 1]);", {"4 rows": "approx"}),
    "stale overflow cleared in entry 0 alone": ("k13_screen.cu", "if (tid < p.entries)", "if (tid < 1u)",
                                                {name: ("ctl[339]", 1) for name in (
                                                    "9 of 12 rows, one NaN", "18 of 24 rows, two rounds", "25 of 32 rows",
                                                    "32 rows, two windows, exact", "3 rows, 3 entries")}),
    "NaN logit reported to entry 0": ("k13_screen.cu", "m / p.entry_rows)->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT",
                                      "0u)->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT",
                                      {"9 of 12 rows, one NaN": ("ctl[83]", 0x106), "15 of 16 rows, NaN parameter": ("ctl[211]", 1)}),
    "overflow reported to entry 0": ("k13_screen.cu", "if (n_s > p.cap) atomicOr(&ctl->flags_out", "if (n_s > p.cap) atomicOr(&p.ctl->flags_out",
                                     {"6 rows, exact": ("ctl[83]", 0x103), "15 of 16 rows, NaN parameter": ("ctl[83]", 0x107),
                                      "18 of 24 rows, two rounds": ("ctl[83]", 0x103), "25 of 32 rows": ("ctl[83]", 0x103),
                                      "32 rows, two windows, exact": ("ctl[211]", 0), "16 entries, uneven windows": ("ctl[211]", 0)}),
    "a full list is an overflow": ("k13_screen.cu", "if (n_s > p.cap)", "if (n_s >= p.cap)", {"4 rows": ("ctl[83]", 0x103)}),
    "margin ignored": ("k13_screen.cu", "__fsub_rn(s_best, p.margin)", "s_best",
                       {name: "ids" for name, c in CASES.items() if c.launches[1:] and any(n > c.min_rank for n in c.stats) and c.margin}),
    "bound of the rank one block too high": ("k13_screen.cu", "rank + 1u == p.min_rank", "rank + 2u == p.min_rank",
                                             {"9 of 12 rows, one NaN": "ids", "18 of 24 rows, two rounds": "ids"}),
    "ties of the warps in one place": ("k13_screen.cu", "before += w < warp ? red[w] : 0u;", "before += 0u;", {"18 of 24 rows, two rounds": "ids"}),
    "candidates past the grid dropped": ("head_rescore.cuh", "i += gridDim.x) {\n    const uint32_t id = ids[i];\n    const uint8_t* tp",
                                         "i += n) {\n    const uint32_t id = ids[i];\n    const uint8_t* tp",
                                         {"6 rows, exact": ("logits[128]", "fill")}),
    "codes of rows 8 to 15 from rows 0 to 7": ("head_rescore.cuh", "rsh = 8u * (r >> 3)", "rsh = 0u",
                                               {name: "logits" for name, c in CASES.items() if c.exact}),
    "NaN is a finite logit": ("head_rescore.cuh", "!isfinite(v)", "isinf(v)", {"6 rows, exact": ("ctl[211]", 1)}),
    "exact fault reported to entry 0": ("head_rescore.cuh", "row_at(p.fault, p.fault_stride, entry)", "p.fault",
                                        {"6 rows, exact": ("ctl[83]", 0x106)}),
}
# What K13 still calls in other kernels' files.
MISSING = {"spk_linear_launch", "spk_m2_draft_head_screen"}

# The build flags of CMakeLists.txt, which the emulator needs.
FLAGS = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off"]


class Bench:
    def __init__(self, folder, sparkplug, extra):
        self.folder, self.cuda = folder, sparkplug / CUDA
        ours, theirs = (ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include", HERE), (self.cuda / x for x in ("kernels", "shim", "include"))
        self.compiler = ["g++", *FLAGS, *(a for a in extra if not a.endswith((".o", ".a"))), *(f"-I{x}" for x in ours),
                         *(f"-isystem{x}" for x in theirs)]
        self.objects = [a for a in extra if a.endswith((".o", ".a"))]
        self.head = f'-DK13_HEAD_SOURCE="{self.cuda / "kernels/k13_head.cu"}"'
        self.common = [self.compile(ROOT / file, f"{Path(file).stem}.o") for file in ("emu/cuda_emu.cpp", "emu/api.cpp", "adapters/sparkplug/runtime.cpp")]
        self.launch = self.compile(HERE / "launch.cpp", "launch.o", self.head)

    def compile(self, source, name, *more):
        subprocess.run([*self.compiler, *more, "-c", source, "-o", self.folder / name], check=True)
        return self.folder / name

    def screen(self, name, change=None, *more):
        """The object of screen.cpp, from a folder of its own with both kernel files, changed as asked."""
        copy = self.folder / f"{name}.source"
        copy.mkdir()
        for file in ("k13_screen.cu", "head_rescore.cuh"):
            text = (self.cuda / "kernels" / file).read_text()
            edits = [change[1:]] if change and change[0] == file else []
            for old, new in edits + (list(CHEVRONS.items()) if file == "head_rescore.cuh" else []):
                if text.count(old) != 1:
                    sys.exit(f"INVALID_CASE: '{old}' is in {file} {text.count(old)} times")
                text = text.replace(old, new)
            (copy / file).write_text(text)
        return self.compile(HERE / "screen.cpp", f"{name}.o", f'-DK13_SOURCE="{copy / "k13_screen.cu"}"', *more)

    def link(self, name, launch, screen):
        return subprocess.run(["g++", launch, screen, *self.common, *self.objects, "-o", self.folder / name], capture_output=True, text=True)

    def program(self, name, screen):
        linked = self.link(name, self.launch, screen)
        if linked.returncode:
            sys.exit(linked.stderr)
        return self.folder / name

    def run(self, program, seeds=SEEDS, inputs="inputs"):
        """{(fill, seed): the capture}, or of the first run that fails its exit code and message"""
        out, captures = program.with_suffix(".out"), {}
        for fill in FILLS:
            for seed in seeds:
                out.unlink(missing_ok=True)
                ran = subprocess.run([program, self.folder / inputs, out, str(seed), str(fill)], capture_output=True, text=True, timeout=900)
                if ran.returncode:
                    return ran.returncode, ran.stderr.strip()
                captures[fill, seed] = out.read_bytes()
        return captures


def wrong_words(want, capture, fill):
    """{case: (its first wrong word, what that holds)}"""
    wrong, at = {}, 0
    for case, fields in want.items():
        for field, data in fields.items():
            got = capture[at:at + len(data)]
            at += len(data)
            if got == data or case in wrong:
                continue
            word = next((i for i in range(0, len(data), 4) if got[i:i + 4] != data[i:i + 4]), 0)
            value = int.from_bytes(got[word:word + 4], "little")
            index = word // 4 - (GUARD if field in ("approx", "ids", "logits", "ctl") else 0)
            wrong[case] = (f"{field}[{index}]", "fill" if value == fill * 0x01010101 else value)
    if at != len(capture):
        wrong["(size)"] = (len(capture), at)
    return wrong


def as_predicted(found, places):
    return set(found) == set(places) and all(found[c][0].startswith(p + "[") if isinstance(p, str) else found[c] == p for c, p in places.items())


def link_gate(bench):
    launch = bench.compile(HERE / "launch.cpp", "open.o", bench.head, "-DK13_LINK_GATE")
    linked = bench.link("gate", launch, bench.screen("screen"))
    unresolved = set(re.findall(r"undefined reference to [`'‘](\w+)", linked.stderr))
    print(f"without the refusals: exit {linked.returncode}, unresolved: {', '.join(sorted(unresolved)) or 'none'}")
    if not linked.returncode:
        print("LINK GATE CLOSED: K13 links")
        return 0
    if unresolved and unresolved <= MISSING and not re.search(r"\berror: (?!ld returned)", linked.stderr):
        print("LINK GATE OPEN: only launchers of other kernels are missing")
        return 4
    print("LINK GATE CHANGED: not the known reasons\n" + linked.stderr)
    return 1


def refusals(bench, program):
    """How many of the two routes that have no result here give one, or stop for another reason."""
    audit = Case(20, 512, 1, 1, ("S", 1, 1, 480, 2048), cap=4, min_rank=1, exact=True, rescore=128)
    audit.ops |= FULL
    (bench.folder / "audit").write_bytes(audit.inputs())
    hints = bench.program("hints", bench.screen("hints", None, "-DSPK_L2_HINTS=1"))
    wrong = 0
    for name, ran, text in (
            ("the audit's full head", bench.run(program, inputs="audit"), "REFUSED: spk_linear_launch (K03) is not linked"),
            ("the default L2 hints, inline PTX", bench.run(hints), "an instruction the emulator does not have")):
        message = ran[1] if isinstance(ran, tuple) else "it ran to the end"
        right = isinstance(ran, tuple) and text in message
        wrong += not right
        print(f"{'refused' if right else 'NOT REFUSED'}: {name}: {message}")
    return wrong


def main():
    options = sys.argv[2:]
    modes, extra = [o for o in options if o.startswith("--")], [o for o in options if not o.startswith("--")]
    if len(sys.argv) < 2 or modes not in ([], ["--falsify"], ["--link-gate"]):
        sys.exit(__doc__)
    sparkplug = Path(sys.argv[1]).resolve()
    for name, digest in SOURCES.items():
        if hashlib.sha256((sparkplug / name).read_bytes()).hexdigest() != digest:
            sys.exit(f"INVALID_CASE: {name} is not the pinned one")
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", ROOT / "adapters/sparkplug/source.sha256"], cwd=sparkplug, check=True)

    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        bench = Bench(folder, sparkplug, extra)
        if modes == ["--link-gate"]:
            return link_gate(bench)

        inputs = b"".join(case.inputs() for case in CASES.values())
        want = {fill: {name: case.expected(fill) for name, case in CASES.items()} for fill in FILLS}
        whole = {fill: b"".join(b"".join(fields.values()) for fields in want[fill].values()) for fill in FILLS}
        for name, data in {"inputs": inputs, **whole}.items():
            digest = hashlib.sha256(data).hexdigest()
            if digest != FROZEN[name]:
                sys.exit(f"INVALID_CASE: {name if name == 'inputs' else hex(name)} has digest {digest}, not the frozen one")
        (folder / "inputs").write_bytes(inputs)

        program = bench.program("k13", bench.screen("k13"))
        captures = bench.run(program)
        if isinstance(captures, tuple):
            sys.exit(f"the run ended with {captures}")
        bad = 0
        for fill in FILLS:
            for a, b in zip(SEEDS, SEEDS[1:]):
                status, report = compare(whole[fill], FROZEN[fill], captures[fill, a], captures[fill, b])
                bad += status != MATCH
                print(f"fill {fill:#x}, seeds {a} and {b}: " + "; ".join(report))
        for key, capture in captures.items():
            for case, place in wrong_words(want[key[0]], capture, key[0]).items():
                print(f"  fill {key[0]:#x}, seed {key[1]}, {case}: {place}")
        print(f"K13 screen and rescore, {len(CASES)} cases: {'MISMATCH' if bad else 'MATCH'}")
        bad += refusals(bench, program)
        if bad or not modes:
            return 1 if bad else 0

        def fault(i, name):
            change, places = FAULTS[name][:3], FAULTS[name][3]
            ran = bench.run(bench.program(f"fault{i}", bench.screen(f"fault{i}", change)), SEEDS[:1])
            if isinstance(places, str):
                right, note, found = isinstance(ran, tuple) and places in ran[1], f"stopped: {places}", ran
            else:
                found = ran if isinstance(ran, tuple) else [wrong_words(want[fill], capture, fill) for (fill, _), capture in ran.items()]
                right = isinstance(found, list) and all(as_predicted(f, places) for f in found)
                note = f"wrong in {len(places)} of {len(CASES)} cases, each where predicted"
            print(f"{'caught' if right else 'FALSIFIER_MISSED'}: {name}; {note if right else found}", flush=True)
            return right

        with ThreadPoolExecutor(2) as pool:
            missed = list(pool.map(fault, range(len(FAULTS)), FAULTS)).count(False)
        print(f"{len(FAULTS) - missed} of {len(FAULTS)} faults caught")
        return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
