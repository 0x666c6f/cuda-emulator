#!/usr/bin/env python3
"""Run Sparkplug's full head and the drafter's screen through K13, with the real K03 launcher, on the CPU emulator.

  check.py SPARKPLUG_GIT_REPOSITORY [--falsify | --keep FOLDER]

Every case twice filled, with three seeds and three block orders, against bytes computed here from the definition; the
calls that have to be refused; and the links that have to fail. --falsify adds broken copies, each of which has to be
wrong where predicted. --keep leaves the program and its inputs in FOLDER. README.md says what this does and does not show.
"""
import hashlib
import math
import os
import random
import re
import struct
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from k13_l1_route import check as k13_l1  # noqa: E402
from k13_screen_rows import check as k13  # noqa: E402
from l1_route import check as l1  # noqa: E402

COMMIT = "daa208b9142bcdd594e85aae89a371ba24d63e94"
SOURCES = {
    **k13_l1.SOURCES,
    l1.CUDA + "kernels/k03_linear.cu": "7e4b3d789f3a46974a450074d8395391819084ea055fbc9a60ef8f87f5bc5fe6",
    l1.CUDA + "kernels/k03_linear.cuh": "b3883b421774d56895ffa6b07f4bae4e98afae70841450fc930a4cc00bf009ef",
    l1.CUDA + "kernels/k03_batch.cu": "2f9f5f246f4ab7199482deaafdde73b78de466f807af6cd4b61f7ededa10ebf1",
    l1.CUDA + "kernels/k04_fp8.cu": "30690a65307768351c9e35cd87c04ce84f6033ff9facd66b32eb57f8a376ff42",
}
# The one statement of the consumer's K03 that g++ cannot take. launches.h counts the calls that replace it.
MMA = ("""  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(zero));
""", "  route_mma(d, a0, a1, a2, a3, b0, b1);\n")
U4 = ("k_linear_u4(LinP p) {", "#undef U4_PRELOAD")  # where that kernel starts and ends
FILLS, SEEDS, ORDERS, GUARD = (0xEE, 0x11), (1, 2, 3), ("ascending", "descending", "seeded:7"), 512
# SHA-256 of all inputs and, for each fill, of all expected bytes
FROZEN = {"inputs": "5f101a082413543c7f9322694256e276686b3408a3d7778c4ae942456a9a0d6b",
          0xEE: "f35f729078bc1cbeb3e288652b3c55d96873362ce266e13ea13ba9f033a1dfc5",
          0x11: "3a52bd03bebe757eb3c8ab731585bdcc7a2c930034cc8951e3e9d023c88664dc"}


def bf16(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def fp32(value):
    """An exact number rounded to FP32: to nearest, ties to even. A zero is +0: K03 adds every range to +0."""
    if not value:
        return Fraction(0)
    exponent = abs(value.numerator).bit_length() - value.denominator.bit_length()
    exponent -= abs(value) < Fraction(2) ** exponent
    unit = Fraction(2) ** max(exponent - 23, -149)
    rounded = round(value / unit) * unit
    assert abs(rounded) < 2 ** 128
    return rounded


class Case(l1.Case):
    """Two activation rows over one head. INT4 codes, zero points and BF16 scales are random, and so are the activations,
    of all magnitudes below 512, so that K03 rounds. The Q2 weights are zero but where both activations are small integers:
    the screen is exact and K13's own numbers alone decide the rest."""

    def __init__(self, seed, v, d, cap, margin, kinds=None, nan_row=None, call="", draft_index=0, draw=0, flags_in=0):
        rng = random.Random(seed)
        self.v, self.d, self.cap, self.margin, self.call = v, d, cap, margin, call
        self.draft_index, self.draw, self.flags_in = draft_index, draw, flags_in
        tiles, groups = v // 16, d // 32
        kinds = kinds or tiles
        self.order = list(range(tiles)) if kinds == tiles else [rng.randrange(kinds) for _ in range(tiles)]
        self.codes = [[rng.getrandbits(4) for _ in range(d)] for _ in range(16 * kinds)]
        self.zeros = [[rng.getrandbits(4) for _ in range(groups)] for _ in range(16 * kinds)]
        self.scales = [[rng.randrange(118, 131) << 7 | rng.getrandbits(7) for _ in range(groups)] for _ in range(16 * kinds)]
        self.bits = [[] for _ in range(l1.ROWS)]
        for row in self.bits:
            for _ in range(groups):
                low, high = rng.choice([(130, 135), (118, 135), (100, 135), (1, 135), (0, 2), (0, 0)])
                row += [rng.getrandbits(1) << 15 | rng.randint(low, high) << 7 | rng.getrandbits(7) for _ in range(32)]
        self.small = sorted(32 * g + c for g in rng.sample(range(groups), 3) for c in rng.sample(range(32), 12))
        for row in self.bits:
            for c in self.small:
                row[c] = struct.unpack("<H", struct.pack("<f", rng.randint(-3, 3))[2:])[0]
        if nan_row is not None:
            self.bits[nan_row][d - 1] = 0x7FC0
        self.x = [[bf16(b) for b in row] for row in self.bits]
        self.weights = [{c: rng.getrandbits(2) for c in self.small} for _ in range(16 * kinds)]
        self.shortlist = [7 * i + 1000 for i in range(v)]
        # K03's plan: k03_linear.cuh u4_ksplit
        self.split = next((c for c in (12, 8, 6, 4, 3, 2) if 4 * c <= groups and tiles * c <= 2304), 1)
        self.solved = [self.solve_row(m) for m in range(l1.ROWS)]

    def inputs(self):
        """As l1.Case, a tile at a time"""
        d, groups = self.d, self.d // 32
        int4, q2 = [], []
        for kind in range(len(self.codes) // 16):
            nibbles, codes = [0] * (2 * d), [0] * d
            for r in range(16):
                for c, code in enumerate(self.codes[16 * kind + r]):
                    nibbles[c // 16 * 32 + 4 * (r % 8) + c % 8 // 2] |= code << 4 * (c % 2 + 2 * (r // 8) + 4 * (c % 16 // 8))
                for c, code in self.weights[16 * kind + r].items():
                    codes[c // 64 * 64 + c % 64 // 32 * 32 + 4 * (r % 8) + c % 8 // 2] |= code << 2 * (c % 2 + 2 * (r // 8) + 4 * (c % 16 // 8)) + 16 * (c % 32 // 16)
            rows = range(16 * kind, 16 * kind + 16)
            tile = (struct.pack(f"<{2 * d}I", *nibbles) + struct.pack(f"<{16 * groups}H", *(self.scales[r][g] for g in range(groups) for r in rows))
                    + b"".join(sum(self.zeros[r][g] << 4 * i for i, r in enumerate(rows)).to_bytes(8, "little") for g in range(groups)))
            int4.append(tile.ljust(-(-len(tile) // 128) * 128, b"\0"))
            q2.append(struct.pack(f"<{d}I", *codes))
        return (struct.pack("<3If3I", self.v, d, self.cap, self.margin, self.draft_index, self.draw, self.flags_in)
                + b"".join(int4[kind] for kind in self.order) + b"".join(q2[kind] for kind in self.order)
                + struct.pack("<I", 0x3C00) * (self.v * d // 64)  # FP16: step 1, offset 0
                + b"".join(struct.pack(f"<{d}H", *row) for row in self.bits) + struct.pack(f"<{self.v}I", *self.shortlist))

    def spread(self, by_kind):
        return [value for kind in self.order for value in by_kind[16 * kind:16 * kind + 16]]

    def solve_row(self, m):
        """(Q2 sums, K03's logits) of activation row m for each head row"""
        x, groups = self.x[m], []
        approx = [float(sum(w * x[c] for c, w in row.items())) for row in self.weights]
        if any(b & 0x7F80 == 0x7F80 for b in self.bits[m]):
            return [math.nan] * self.v, [math.nan] * self.v
        for g in range(self.d // 32):
            # x = fixed * 2^(top - 156), fixed rounded to nearest, halves away from zero, as four digits -136 to 119 of base 256,
            # each of them two digits -8 to 7 of base 16
            top = max(1, *(b >> 7 & 255 for b in self.bits[m][32 * g:32 * g + 32]))
            digits = []
            for value in x[32 * g:32 * g + 32]:
                fixed = math.floor(abs(Fraction(value)) * Fraction(2) ** (156 - top) + Fraction(1, 2)) * (-1 if value < 0 else 1)
                nibbles = []
                for _ in range(8):
                    nibbles.append((fixed + 8) % 16 - 8)
                    fixed = (fixed - nibbles[-1]) // 16
                assert fixed == 0
                digits.append([nibbles[2 * t] + 16 * nibbles[2 * t + 1] for t in range(4)])
            half = -((156 - top) // 2)  # toward zero
            groups.append((digits, Fraction(2) ** half, Fraction(2) ** (top - 156 - half)))
        logits = []
        for codes, zeros, scales in zip(self.codes, self.zeros, self.scales):
            total = Fraction(0)
            for part in range(self.split):
                lanes = [Fraction(0)] * 4
                for g in range(part * len(groups) // self.split, (part + 1) * len(groups) // self.split):
                    digits, first, second = groups[g]
                    scale = fp32(Fraction(bf16(scales[g])) * first)
                    for t in range(4):
                        whole = sum((code - zeros[g]) * d[t] for code, d in zip(codes[32 * g:32 * g + 32], digits))
                        lanes[t] = fp32(scale * fp32(whole * second * 256 ** t) + lanes[t])  # the product fits in 24 bits
                total = fp32(total + fp32(fp32(lanes[0] + lanes[1]) + fp32(lanes[2] + lanes[3])))
            logits.append(float(total))
            # K03's number is the matrix product but for rounding. Every term is exact in FP64, and so is fsum's sum.
            terms = [bf16(scales[c // 32]) * (code - zeros[c // 32]) * a for c, (code, a) in enumerate(zip(codes, x))]
            assert abs(logits[-1] - math.fsum(terms)) <= 2 ** -20 * math.fsum(map(abs, terms))
        return self.spread(approx), self.spread(logits)

    def solve(self, m):
        """For l1.Case.expected"""
        approx, logits = self.solved[m]
        if approx[0] != approx[0]:
            return approx, [], []
        best = max(approx)
        for level in range(6):
            chosen = [i for i, a in enumerate(approx) if a >= best - (self.margin / 2 ** level if level < 5 else 0)]
            if len(chosen) <= self.cap:
                break
        return approx, chosen[:self.cap], [logits[i] for i in chosen[:self.cap]]

    def expected(self, fill):
        """{field: bytes}: what ROUTE_FULL gets, then what the driver writes"""
        blank, argmax = bytes([fill]), self.call != "no argmax"
        guard = blank * GUARD
        picks, control = bytearray(blank * 8), bytearray(blank * 1024)
        for m, (_, logits) in enumerate(self.solved):
            broken = logits[0] != logits[0]
            if argmax:
                struct.pack_into("<I", picks, 4 * m, self.shortlist[0 if broken else logits.index(max(logits))])
            struct.pack_into("<II", control, 512 * m + 328, 1, 0x100 | (l1.NUMERIC_FAULT if broken else 0))
        logits = b"".join(b"\0\0\xc0\x7f" if a != a else struct.pack("<f", a) for _, row in self.solved for a in row)
        tiles, groups, each = self.v // 16, self.d // 32, 24 // self.split
        blocks = min(96, -(-tiles // each))
        head = [("k_linear_u4", blocks, 1, 768, 4 * (70 * groups + 24 * 80), tiles * groups), ("k_head_post", 1 if argmax else 20, 1, 1024, 0, 0)]
        draft = [("k_q2_screen<R>", 64, 1, 32 * -(-max(1, -(-tiles // 64)) // 2), 8 * self.d, 0), ("k_q2_select", l1.ROWS, 1, 1024, 0, 0),
                 ("k_rescore_u4", min(self.cap, 128), l1.ROWS, 32 * max(self.split, 4), 0, 0), ("k_pick", l1.ROWS, 1, 128, 0, 0)]
        text = "".join(f"{name} {x},{y},1 {threads},1,1 {smem} {mma}\n" for name, x, y, threads, smem, mma in head * 2 + draft)
        fields = {"K13 status": bytes(12), "K13 logits": guard + logits + guard, "K13 argmax": guard + bytes(picks) + guard,
                  "K13 ctl": guard + bytes(control) + guard, "launches": text.encode()}
        rest = super().expected(fill)
        rest["launches"] = struct.pack("<I", 4) + b"".join(struct.pack("<5I", ord(k), *what[1:5]) for k, what in zip("SCUP", draft))
        return {**fields, **{f"L1 {name}": data for name, data in rest.items()}}


CASES = {
    "one block": Case(1, 32, 512, 32, 24.0),
    "two blocks": Case(2, 160, 512, 16, 40.0),
    "twelve column ranges": Case(3, 80, 1536, 12, 30.0),
    "a row without a number": Case(4, 48, 512, 8, 16.0, nan_row=1),
    "no argmax": Case(5, 64, 1024, 8, 16.0, call="no argmax", draft_index=3),
    "all 96 blocks": Case(6, 9216, 512, 64, 8.0, kinds=5),
}
# A warp that needs a second line of scales: the first head too wide, the first too high, and two rounds of tiles
WIDE = {"2048 columns": Case(9, 80, 2048, 12, 30.0), "9232 rows": Case(10, 9232, 512, 8, 8.0, kinds=5), "two rounds": Case(11, 36880, 512, 8, 8.0, kinds=5)}
LINE = "k_linear_u4 with more than one line of scales for a warp"
SMALL = dict(v=32, cap=8, margin=16.0)
DONE = "k_linear_u4 k_head_post"
# {call: (case, ROUTE_CALL, what stops it, the kernels that ran before)}
REFUSED = {
    **{f"full head, {n} rows": (Case(7, d=512, **SMALL), f"rows {n}", "k_linear_u4_rows<R>", "") for n in (2, 3, 4)},
    **{f"full head, {n} rows": (Case(7, d=512, **SMALL), f"rows {n}", "k_linear_u4_batch<NS, W>", "") for n in (5, 32)},
    "full head, 256 columns": (Case(8, d=256, **SMALL), "", "k_linear_decode<FMT>", ""),
    **{f"full head, {name}": (case, "", LINE, "") for name, case in WIDE.items()},
    "full head and K13's own screen": (Case(7, d=512, **SMALL), "screen", "k_head_screen<R>", DONE),
    "a draft of 256 columns": (Case(8, d=256, **SMALL), "draft only", "k_rescore_mma", "k_q2_screen<R> k_q2_select"),
    "a draft with confidence": (Case(7, d=512, draft_index=3, flags_in=l1.CONFIDENCE, **SMALL), "", "expf", f"{DONE} {DONE} k_q2_screen<R> k_q2_select k_rescore_u4"),
    "a sampled draft": (Case(7, d=512, draft_index=3, draw=1, **SMALL), "", "k_pick_draw", f"{DONE} {DONE} k_q2_screen<R> k_q2_select k_rescore_u4"),
}
ALL, FULL, DRAFT = set(CASES), {"K13 logits", "K13 argmax"}, {"L1 logits", "L1 argmax", "L1 ctl"}
# {broken copy: (file, [(text, instead)], the fields that may be wrong, the first of them, the cases, all block orders?)}
BROKEN = {
    "K03 drops the zero point": ("k03_linear.cu", [("const int s = sd[g * 4u + t];", "const int s = 0 * sd[g * 4u + t];")], FULL, "K13 logits", ALL),
    "K03 weighs all digits alike": ("k03_linear.cu", [("const uint32_t tbits = t << 26;", "const uint32_t tbits = 0u;")], FULL, "K13 logits", ALL),
    "K03 takes row r's scale for r + 8": ("k03_linear.cu", [("scl[(g & 3u) * 16u + 8u]", "scl[(g & 3u) * 16u]")], FULL, "K13 logits", ALL),
    "K03 adds a warp's lanes in another order": ("k03_linear.cu", [("0xFFFFFFFFu, tl, 1)", "0xFFFFFFFFu, tl, 3 - 1)"), ("0xFFFFFFFFu, tl, 2)", "0xFFFFFFFFu, tl, 1)")], FULL, "K13 logits", ALL),
    "K03 adds the column ranges backwards": ("k03_linear.cu", [("part[(tl2 * KS + k) * 16u + row]", "part[(tl2 * KS + KS - 1u - k) * 16u + row]")], FULL, "K13 logits", ALL),
    "K03 ignores the commit row": ("k03_linear.cu", [("const uint32_t row0 = first_row(p);", "const uint32_t row0 = 0u;")], FULL | {"K13 ctl"}, "K13 logits", ALL),
    "K13 does not call K03": ("k13_head.cu", [('SPK_TRY(spk_linear_launch(rt, &l, "K13", true));', "")], FULL | {"K13 ctl", "launches"}, "K13 logits", ALL),
    "K13 does not apply the shortlist": ("k13_head.cu", [("shortlist ? shortlist[best] : best", "best")], {"K13 argmax"}, "K13 argmax", ALL - {"no argmax"}),
    "L1 drops the zero point": (l1.RESCORE, [("& 15u) - zp;", "& 15u) - 0 * zp;")], DRAFT, "L1 logits", ALL),
}
# Every block of K03 but the last also clears what the next one writes: right as long as the next one comes later.
OVERLAP = ("k03_linear.cu", [("store_out(p, row0, tile2 * 16u + row, v);",
                              "store_out(p, row0, tile2 * 16u + row, v);\n"
                              "        if (blockIdx.x + 1u < gridDim.x && tile2 + TPR < tiles) store_out(p, row0, (tile2 + TPR) * 16u + row, 0.0f);")])
SEVERAL = {"two blocks", "twelve column ranges", "no argmax", "all 96 blocks"}  # K03 runs more than one block
LINKS = {"k03_linear": {"spk_linear_launch"}, "k03_batch": {"spk_linear_batch", "spk_linear_batch_takes"}, "k04_fp8": {"spk_linear_fp8", "spk_linear_fp8_takes"}}


class Bench:
    def __init__(self, folder, sparkplug, pool):
        self.folder, self.kernels, self.pool = folder, sparkplug / l1.CUDA / "kernels", pool
        (folder / "l1").mkdir()
        self.l1 = l1.Bench(folder / "l1", sparkplug)
        self.objects = dict(pool.map(lambda name: (name, self.build(name)), ("k03_linear", "k03_batch", "k04_fp8", "k13_head", "k13_screen", "route")))

    def build(self, name, edits=(), tag="", mma=True, more=()):
        """One object. `edits` change a temporary copy of the consumer's file, each at the one place where its text is."""
        out, folder = self.folder / f"{name}{tag}.o", self.folder / f"{name}{tag}.source"
        source, include = self.kernels / f"{name}.cu", f'"{HERE / "kernel.inc"}"'
        if name in ("k13_screen", "route"):
            change = (l1.RESCORE, *edits[0]) if edits else None
            made = self.l1.copy(f"{name}{tag}", change).split('"')[1]  # the <<<...>>> of both as spk_launch
            if name == "k13_screen":
                source = Path(made).with_name("k13_screen.cu")
                source.write_bytes((self.kernels / "k13_screen.cu").read_bytes())
        elif edits or name == "k03_linear":
            folder.mkdir()
            text = source.read_text()
            start = end = 0
            if edits and name == "k03_linear":
                start = text.index(U4[0])
                end = text.index(U4[1], start)
            part = text[start:end or None]
            for old, new in edits:
                if part.count(old) != 1:
                    sys.exit(f"INVALID_CASE: '{old}' is in {name}.cu {part.count(old)} times")
                part = part.replace(old, new)
            text = text[:start] + part + (text[end:] if end else "")
            if name == "k03_linear" and mma:
                if text.count(MMA[0]) != 1:
                    sys.exit("INVALID_CASE: the u4 s4 mma is not once in k03_linear.cu")
                text = text.replace(*MMA)
            source = folder / f"{name}.cu"
            source.write_text(text)
        where = f'-DROUTE_SOURCE="{source}"'
        tests = HERE.parent
        arguments = {
            "k03_linear": ["-DROUTE_MMA", '-DROUTE_KERNELS="k_linear_u4"', "-DREGION=linear_region", where, f"-DSOURCE={include}", tests / "k03_primitives/kernel.cpp"],
            "k03_batch": ["-DBATCH", "-DREGION=batch_region", where, f"-DSOURCE={include}", tests / "k03_primitives/kernel.cpp"],
            "k04_fp8": ["-DFP8", "-DREGION=fp8_region", where, f"-DSOURCE={include}", tests / "k03_primitives/kernel.cpp"],
            "k13_head": ["-DK13_LINK_GATE", '-DROUTE_KERNELS="k_head_post"', where, f"-DK13_HEAD_SOURCE={include}", tests / "k13_l1_route/head.cpp"],
            "k13_screen": [where, f"-DK13_SOURCE={include}", tests / "k13_screen_rows/screen.cpp"],
            "route": ["-DSPARKPLUG_EMU_ATOMIC_AND_U32", *(f"-D{switch}" for switch in k13_l1.CORE), *(f"-DL1_WITHOUT_{own}" for own in k13_l1.CORE.values()),
                      f'-DL1_COPY="{made}"' if name == "route" else "", f'-DL1_SOURCE="{HERE / "entry.inc"}"', tests / "l1_route/route.cpp"],
        }[name]
        subprocess.run([*self.l1.compiler, "-Wno-unused-function", "-Wno-unused-variable", f"-I{HERE}", *arguments, *more, "-c", "-o", out], check=True)
        return out

    def link(self, name, without=None, **other):
        objects = {**self.objects, **other}
        objects.pop(without, None)
        return subprocess.run(["g++", *objects.values(), *self.l1.common, "-o", self.folder / name], capture_output=True, text=True), self.folder / name

    def program(self, name, **other):
        linked, program = self.link(name, **other)
        if linked.returncode:
            sys.exit(linked.stderr)
        return program

    def run(self, program, case, fill, seed, order, call=None):
        """(the process, {field: bytes} of what it wrote), in a folder of its own"""
        with tempfile.TemporaryDirectory(dir=self.folder) as d:
            given, out, full = (Path(d) / name for name in ("inputs", "out", "full"))
            given.write_bytes(case.packed)
            ran = subprocess.run([program, given, out, str(seed), str(fill)], capture_output=True, text=True, timeout=3600,
                                 env={**os.environ, "SPARKPLUG_EMU_BLOCK_ORDER": order, "ROUTE_CALL": case.call if call is None else call, "ROUTE_FULL": str(full)})
            return ran, *(path.read_bytes() if path.exists() else b"" for path in (full, out))


def wrong_fields(want, ran, full, out):
    """The fields that differ, in order"""
    if ran.returncode:
        return [f"exit {ran.returncode}: {ran.stderr.strip()}"]
    wrong, at = [], 0
    split = sum(len(data) for name, data in want.items() if not name.startswith("L1 "))
    if len(full) != split and full[:4]:  # a launch more or less changes the log's length only
        kept = split - len(want["launches"])
        full = full[:kept] + full[kept:].ljust(len(want["launches"]), b"\0")[:len(want["launches"])]
    got = full + out
    for name, data in want.items():
        if got[at:at + len(data)] != data:
            wrong.append(name)
        at += len(data)
    return wrong + (["(size)"] if at != len(got) else [])


def agree(case, full, out):
    """L1's exact logits against K13's of the same head row, both as the program wrote them. The number compared."""
    v, compared = case.v, 0
    logits, base = full[12 + GUARD:12 + GUARD + 8 * v], 4 + 84
    approx = out[base + GUARD:base + GUARD + 8 * (v + 64)]
    ids_at = base + 2 * GUARD + 8 * (v + 64) + GUARD
    exact_at = ids_at + 8 * case.cap + 2 * GUARD
    for m in range(l1.ROWS):
        count, = struct.unpack_from("<I", approx, 4 * (m * (v + 64) + v))
        for i in range(m * case.cap, m * case.cap + count):
            head_row, = struct.unpack_from("<I", out, ids_at + 4 * i)
            if out[exact_at + 4 * i:exact_at + 4 * i + 4] != logits[4 * (m * v + head_row):4 * (m * v + head_row) + 4]:
                return -1
            compared += 1
    return compared


def extract(repository, folder):
    with subprocess.Popen(["git", "--no-replace-objects", "-C", repository, "archive", COMMIT, *(l1.CUDA + d for d in ("kernels", "include", "shim"))],
                          stdout=subprocess.PIPE) as git:
        with tarfile.open(fileobj=git.stdout, mode="r|") as tar:
            tar.extractall(folder, filter="data")
    if git.returncode:
        sys.exit(f"INVALID_CASE: git archive {COMMIT}")
    for name, digest in SOURCES.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            sys.exit(f"INVALID_CASE: {name} is not the pinned one")


def main():
    options = sys.argv[2:]
    keep = Path(options[1]).resolve() if len(options) == 2 and options[0] == "--keep" else None
    if len(sys.argv) < 2 or not (keep or options in ([], ["--falsify"])):
        sys.exit(__doc__)
    wrong = 0

    def report(right, text):
        nonlocal wrong
        wrong += not right
        print(f"{'as predicted' if right else 'WRONG'}: {text}", flush=True)

    for case in [*CASES.values(), *(what[0] for what in REFUSED.values())]:
        case.packed = case.inputs()
    want = {(name, fill): case.expected(fill) for name, case in CASES.items() for fill in FILLS}
    for key in ("inputs", *FILLS):
        data = b"".join(case.packed if key == "inputs" else b"".join(want[name, key].values()) for name, case in CASES.items())
        if hashlib.sha256(data).hexdigest() != FROZEN.get(key):
            print(f"INVALID_CASE: {key if key == 'inputs' else hex(key)} has digest {hashlib.sha256(data).hexdigest()}, not the frozen one")
            wrong += 1

    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(8) as pool:
        folder = Path(d)
        (folder / "consumer").mkdir()
        extract(sys.argv[1], folder / "consumer")
        bench = Bench(folder, folder / "consumer", pool)
        program = bench.program("route")
        if keep:
            keep.mkdir()
            (keep / "route").write_bytes(program.read_bytes())
            (keep / "route").chmod(0o755)
            for name, case in CASES.items():
                (keep / f"{name.replace(' ', '_')}.inputs").write_bytes(case.packed)

        runs = {(name, fill, seed, order): pool.submit(bench.run, program, CASES[name], fill, seed, order)
                for name in reversed(CASES) for fill in FILLS for seed in SEEDS for order in ORDERS}
        for name, case in CASES.items():
            bad, compared = {}, set()
            for key, future in runs.items():
                if key[0] == name:
                    result = future.result()
                    found = wrong_fields(want[key[:2]], *result)
                    if found:
                        bad[key[1:]] = found
                    else:
                        compared.add(agree(case, *result[1:]))
            report(not bad and compared and min(compared) > 0,
                   f"{name}, {case.v} x {case.d}: {len(FILLS) * len(SEEDS) * len(ORDERS)} runs, wrong {bad or 'none'}; L1's exact logits equal to K13's: {sorted(compared)}")

        runs = {(name, order): pool.submit(bench.run, program, case, FILLS[0], SEEDS[0], order, call) for name, (case, call, *_) in REFUSED.items() for order in ORDERS}
        for (name, order), future in runs.items():
            (*_, what, before), (ran, full, out) = REFUSED[name], future.result()
            right = ran.returncode == -6 and f"REFUSED: {what} after [{before}] (" in ran.stderr and not full and not out
            report(right, f"{name}, {order}: exit {ran.returncode}, {ran.stderr.strip()}")

        for without, names in LINKS.items():
            linked, _ = bench.link(f"without_{without}", without=without)
            missing = set(re.findall(r"undefined reference to [`'‘](\w+)", linked.stderr))
            report(linked.returncode and missing == names, f"link without {without}.cu: exit {linked.returncode}, missing {sorted(missing)}")

        if options == ["--falsify"]:
            falsify(bench, want, report)
    print("K13 K03 ROUTE CHANGED" if wrong else "K13 K03 ROUTE MATCHES")
    return 1 if wrong else 0


def falsify(bench, want, report):
    pool, fill = bench.pool, FILLS[0]
    owner = {l1.RESCORE: "route"}

    def broken(number, file, edits, **more):
        name = owner.get(file, file.split(".")[0])
        return bench.program(f"broken{number}", **{name: bench.build(name, edits, f"_{number}", **more)})

    programs = {name: pool.submit(broken, i, *what[:2]) for i, (name, what) in enumerate(BROKEN.items())}
    anyway = pool.submit(broken, "anyway", "k03_linear.cu", [], more=["-DROUTE_ANY_RANGES"])
    overlap, trapped = pool.submit(broken, "overlap", *OVERLAP), pool.submit(broken, "trapped", "k03_linear.cu", [], mma=False)
    programs = {name: future.result() for name, future in programs.items()}
    runs = {(name, case): pool.submit(bench.run, program, CASES[case], fill, SEEDS[0], ORDERS[0]) for name, program in programs.items() for case in CASES}
    for name, (_, _, fields, first, cases) in BROKEN.items():
        found = {case: wrong_fields(want[case, fill], *runs[name, case].result()) for case in CASES}
        found = {case: names for case, names in found.items() if names}
        right = set(found) == cases and all(names[0] == first and set(names) <= fields for names in found.values())
        report(right, f"broken copy '{name}': {found}")
    for order, cases in {"ascending": set(), "descending": SEVERAL, "seeded:7": SEVERAL}.items():
        found = {case: wrong_fields(want[case, fill], *bench.run(overlap.result(), CASES[case], fill, SEEDS[0], order)) for case in CASES}
        found = {case: names for case, names in found.items() if names}
        report(set(found) == cases and all(names[0] == "K13 logits" and set(names) <= FULL for names in found.values()),
               f"broken copy 'a block clears its successor's tile', {order}: {found or 'nothing wrong'}")
    for name, case in WIDE.items():
        runs = [bench.run(anyway.result(), case, fill, seed, ORDERS[0]) for seed in SEEDS]
        wrongs = [wrong_fields(case.expected(fill), *result) for result in runs]
        report(all(names[:1] == ["K13 logits"] and set(names) <= FULL for names in wrongs) and len({full for _, full, _ in runs}) == len(SEEDS),
               f"without that refusal, {name}: {len({full for _, full, _ in runs})} different results for {len(SEEDS)} seeds, wrong {wrongs}")
    ran, full, out = bench.run(trapped.result(), CASES["one block"], fill, SEEDS[0], ORDERS[0])
    report(ran.returncode == -6 and "an instruction the emulator does not have (" in ran.stderr and not full and not out,
           f"K03's mma left as it is: exit {ran.returncode}, {ran.stderr.strip()}")


if __name__ == "__main__":
    sys.exit(main())
