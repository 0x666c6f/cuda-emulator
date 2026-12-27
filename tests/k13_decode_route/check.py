#!/usr/bin/env python3
"""Run Sparkplug's full head through K13 and K03's FP16 path, k_linear_decode<W_INT4>, on the CPU emulator.

  check.py SPARKPLUG_GIT_REPOSITORY [--falsify | --keep FOLDER]

Every case twice filled, with three seeds and three block orders, against bytes computed here in integers; the calls that
have to be refused; and the links that have to fail. --falsify adds copies that round elsewhere and must not differ, and
broken copies, each of which has to be wrong where predicted. --keep leaves the program and its inputs in FOLDER.
README.md says what this does and does not show.
"""
import hashlib
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from k13_k03_route import check as merged  # noqa: E402

l1 = merged.l1
FILLS, SEEDS, ORDERS, GUARD = merged.FILLS, merged.SEEDS, merged.ORDERS, 512
INT4, MXFP8, RAW_BF16 = 16, 17, 1  # SPK_FMT_*
SCREEN, FULL, ARGMAX, DRAFT = 1, 4, 8, 1  # SPK_HEAD_*, SPK_M2_HEAD_DRAFT
LIMIT = 98304  # k03_linear.cuh kSmemLimit
# SHA-256 of all inputs and, for each fill, of all expected bytes
FROZEN = {"inputs": "b43f883de8b0215c79b73ce143c4ec9b49f40c465e0ef965a7a62a6f167e8776",
          0xEE: "dc8052d8112530456d708487f36b6db6830f3298c04d31c744dd8a9ad725ee95",
          0x11: "c7a8ce3f30790dba913e7c59e61f0184634716ce6d3299d51534a759c3d160a6"}


def bf16(value):
    word = struct.pack("<f", value)
    assert word[:2] == b"\0\0" and struct.unpack("<f", word)[0] == value
    return struct.unpack("<H", word[2:])[0]


class Case:
    """A head of random codes, zero points and scales, and random activations: integers times a power of two, so small
    that every logit is an exact FP32 number. `x_most`: the largest activation, in quarters. `s`: the scales' integers."""

    def __init__(self, seed, v, k, rows, x_most=15, s=(8, 15), shifts=3, kinds=None, ops=FULL | ARGMAX, format=INT4, reserved=0):
        rng = random.Random(seed)
        self.v, self.k, self.rows, self.ops, self.format, self.reserved = v, k, rows, ops, format, reserved
        self.held, tiles, groups = max(rows, 2), v // 16, k // 32
        kinds = kinds or tiles
        self.order = list(range(tiles)) if kinds == tiles else [rng.randrange(kinds) for _ in range(tiles)]
        self.codes = [[rng.getrandbits(4) for _ in range(k)] for _ in range(16 * kinds)]
        self.zeros = [[rng.getrandbits(4) for _ in range(groups)] for _ in range(16 * kinds)]
        # integers; as numbers, x is in units of 2^-2 and s in units of 2^-10
        self.s = [[rng.randint(*s) << rng.randrange(shifts) for _ in range(groups)] for _ in range(16 * kinds)]
        self.x = [[rng.randint(-x_most, x_most) for _ in range(k)] for _ in range(self.held)]
        self.x_unit, self.s_unit = 2.0 ** -2, 2.0 ** -10
        self.x_bits = self.s_bits = None  # {(row, column or group): BF16 word} put in afterwards
        self.shortlist = [7 * i + 1000 for i in range(v)]

    def inputs(self):
        k, groups, tiles = self.k, self.k // 32, []
        for kind in range(len(self.codes) // 16):
            rows, nibbles = range(16 * kind, 16 * kind + 16), [0] * (2 * k)
            for r in range(16):
                for c, code in enumerate(self.codes[16 * kind + r]):
                    nibbles[c // 16 * 32 + 4 * (r % 8) + c % 8 // 2] |= code << 4 * (c % 2 + 2 * (r // 8) + 4 * (c % 16 // 8))
            scales = [(self.s_bits or {}).get((r, g), bf16(self.s[r][g] * self.s_unit)) for g in range(groups) for r in rows]
            tile = (struct.pack(f"<{2 * k}I", *nibbles)[:256 * groups] + struct.pack(f"<{16 * groups}H", *scales)
                    + b"".join(sum(self.zeros[r][g] << 4 * i for i, r in enumerate(rows)).to_bytes(8, "little") for g in range(groups)))
            size = {INT4: 296 * groups, MXFP8: 528 * groups, RAW_BF16: 32 * k}[self.format]
            tiles.append(tile.ljust(-(-size // 128) * 128, b"\0"))
        x = b"".join(struct.pack("<H", (self.x_bits or {}).get((m, c), bf16(i * self.x_unit))) for m, row in enumerate(self.x) for c, i in enumerate(row))
        head = b"".join(tiles[kind] for kind in self.order)
        return (struct.pack("<8I", self.v, k, self.rows, self.format, self.ops, self.reserved, len(tiles[0]), len(head))
                + head + x + struct.pack(f"<{self.v}I", *self.shortlist))

    def solve(self):
        """The logits, [row of x][row of the head], and the largest S / u of decode.inc, both from the definition alone"""
        def low(i):
            return i & -i
        logits, largest, unit = [], 0, self.x_unit * self.s_unit
        for x in self.x:
            by_kind = []
            lows = [min((low(abs(i)) for i in x[g:g + 32] if i), default=0) for g in range(0, self.k, 32)]
            for codes, zeros, s in zip(self.codes, self.zeros, self.s):
                by_kind.append(sum(s[c // 32] * (code - zeros[c // 32]) * i for c, (code, i) in enumerate(zip(codes, x))))
                size = sum(s[c // 32] * (code + zeros[c // 32]) * abs(i) for c, (code, i) in enumerate(zip(codes, x)))
                largest = max(largest, size // min((low(a) * b for a, b in zip(s, lows) if a and b), default=1))
            logits.append([by_kind[16 * kind + r] * unit for kind in self.order for r in range(16)])
        return logits, largest

    def plan(self):
        """K03's column ranges and the activation rows of each launch: decode_ksplit, decode_smem and launch_tiles"""
        tiles, groups = self.v // 16, self.k // 32

        def smem(ks, m):
            return 4 * (256 + 512 * ks + 512 + 8 * groups) + 2 * m * self.k
        ks = 1 if tiles >= 768 else 2 if tiles >= 384 else 4 if tiles >= 192 else 8
        while ks > 1 and (ks > groups or smem(ks, 1) > LIMIT):
            ks //= 2
        per = max(m for m in range(1, self.rows + 1) if smem(ks, m) <= LIMIT)
        return ks, [(m, smem(ks, m)) for m in (min(per, self.rows - r) for r in range(0, self.rows, per))], smem(ks, 1)

    def expected(self, fill):
        """{field: bytes}, in the order in which route.cpp writes them"""
        blank, (logits, self.largest) = bytes([fill]), self.solve()
        assert self.largest < 2 ** 24
        argmax, fields = self.ops & ARGMAX, {}
        for call, rows in (("all", range(self.rows)), ("commit", [self.held - 1])):
            y, picks, ctl = bytearray(blank * (4 * self.v * self.held)), bytearray(blank * (4 * self.held)), bytearray(blank * 512)
            for m in rows:
                struct.pack_into(f"<{self.v}f", y, 4 * self.v * m, *logits[m])
                if argmax:
                    struct.pack_into("<I", picks, 4 * m, self.shortlist[logits[m].index(max(logits[m]))])
            struct.pack_into("<II", ctl, 328, self.held - 1, 0x100)
            fields.update({f"{call} {name}": blank * GUARD + bytes(data) + blank * GUARD for name, data in (("logits", y), ("argmax", picks), ("ctl", ctl))})
        tiles, (ks, launches, alone) = self.v // 16, self.plan()
        post = f"k_head_post {1 if argmax else 20},1,1 1024,1,1 0 0\n"
        decode = [f"k_linear_decode<FMT> {-(-tiles // 4)},1,1 {128 * ks},1,1 {smem} {tiles * (self.k // 32) * 2}\n" for smem in [s for _, s in launches] + [alone]]
        fields["launches"] = ("".join(decode[:-1]) + post + decode[-1] + post).encode()
        return fields


def edge(over):
    """Two groups of columns with sums that reach 2^24 - 1 units, or one more: 4096 * 15 * (256 + 17) + 15 * (256 + 17)"""
    case = Case(0, 16, 64, 1)
    case.x = [[256, 17, 1] + [0] * 29 + [256, 17, 1] + [0] * 29, [0] * 31 + [-1] + [-256, 17, 1] + [0] * 29]
    case.zeros, case.s = [[0, 0] for _ in range(16)], [[4096, 1] for _ in range(16)]
    case.codes = [[15, 15] + [0] * 30 + [(20 - r) % 16, 15, int(over and r == 5)] + [0] * 29 for r in range(16)]
    case.x_unit = case.s_unit = 1.0
    return case


def changed(x=None, s=None, **more):
    """The first refused head with one activation or scale of its own"""
    case = Case(20, 48, 416, 1, **more)
    case.x_bits, case.s_bits = x and {(0, 100): x}, s and {(17, 5): s}
    return case


def rounding():
    """Activations and scales of eight random bits over many binades: normal FP16 numbers, sums that FP32 has to round"""
    case, rng = Case(21, 48, 416, 2), random.Random(21)
    case.x_bits = {(m, c): rng.getrandbits(1) << 15 | rng.randint(115, 140) << 7 | rng.getrandbits(7) for m in range(2) for c in range(416)}
    case.s_bits = {(r, g): rng.randint(110, 125) << 7 | rng.getrandbits(7) for r in range(48) for g in range(13)}
    return case


SMALL = dict(x_most=3, s=(4, 7), shifts=2)
CASES = {
    "one row, a block of three tiles": Case(1, 48, 416, 1),
    "eight rows": Case(2, 80, 1056, 8),
    "four column ranges": Case(3, 3088, 352, 3, kinds=5),
    "two column ranges": Case(4, 6160, 160, 2, kinds=5),
    "one column range": Case(5, 12304, 96, 5, kinds=5),
    "four ranges for want of memory": Case(6, 16, 26304, 1, **SMALL),
    "four rows in two launches": Case(7, 32, 8800, 4, **SMALL),
    "one group": Case(8, 64, 32, 6),
    "no argmax": Case(9, 128, 736, 7, ops=FULL),
    "the largest sums": edge(False),
}
DECODE, WITH = "k_linear_decode<FMT>", "k_linear_decode<W_INT4> with "
ROUND = WITH + "sums that FP32 may have to round"
# {call: (case, what stops it, the kernels that ran before)}
REFUSED = {
    "512 columns": (Case(11, 32, 512, 1), "k_linear_u4", ""),
    "512 columns, 3 rows": (Case(11, 32, 512, 3), "k_linear_u4_rows<R>", ""),
    "512 columns, 5 rows": (Case(11, 32, 512, 5), "k_linear_u4_batch<NS, W>", ""),
    "9 rows": (Case(12, 48, 416, 9), "k_linear_fp16_batch<FMT, NB, W>", ""),
    "5 rows that one launch cannot hold": (Case(12, 16, 8800, 5, **SMALL), "k_linear_fp16_batch<FMT, NB, W>", ""),
    "an MXFP8 head": (Case(13, 48, 416, 1, format=MXFP8), "k_linear_decode<W_MXFP8>", ""),
    "a BF16 head": (Case(13, 48, 416, 1, format=RAW_BF16), "k_linear_decode_bf16", ""),
    "K13's own screen after the head": (Case(14, 48, 416, 1, ops=FULL | SCREEN), "spk_head_q2_screen (K13), not linked", f"{DECODE} k_head_post"),
    "a draft of L1": (Case(14, 48, 416, 1, ops=SCREEN, reserved=DRAFT), "spk_m2_draft_head_screen (L1), not linked", ""),
    "sums of 2^24 units": (edge(True), ROUND, ""),
    "sums that need rounding": (rounding(), ROUND, ""),
    "a NaN activation": (changed(x=0x7FC0), WITH + "an activation that is not finite", ""),
    "an infinite activation": (changed(x=0xFF80), WITH + "an activation that is not finite", ""),
    "an activation of 2^16": (changed(x=0x4780), WITH + "an activation that is no normal FP16 number", ""),
    "an activation of 2^-15": (changed(x=0x3800), WITH + "an activation that is no normal FP16 number", ""),
    "an infinite scale": (changed(s=0x7F80), WITH + "a scale that is no normal number", ""),
    "a subnormal scale": (changed(s=0x0001), WITH + "a scale that is no normal number", ""),
}
INVALID = {"424 columns": (424, 48, "malformed INT4G32_T16 [48, 424]"), "40 rows of the head": (416, 40, "malformed INT4G32_T16 [40, 416]")}

ALL = set(CASES)
UNEVEN = {name for name, case in CASES.items() if case.k // 32 % case.plan()[0]}
LONG = {name for name, case in CASES.items() if -(-(case.k // 32) // case.plan()[0]) > 4}
SEVERAL = {name for name, case in CASES.items() if case.v > 64}  # more than one block
WINDOWS = {name for name, case in CASES.items() if case.plan()[1][0][0] > 2}  # a launch of three rows or more
LOGITS, PICKS, CTL = ({f"{call} {what}" for call in ("all", "commit")} for what in ("logits", "argmax", "ctl"))
KERNEL, LAUNCHER = "k_linear_decode(LinP p) {", "SpkStatus launch_tiles("
# The same numbers by another way: {copy: (edits, switches)}. The first is what nvcc may make of the four lines.
SAME = {
    "both products fused": ([(KERNEL, f"tot[{i}] += gs.{s} * (c[{i}] - gs.{z} * {x});", f"tot[{i}] = __fmaf_rn(gs.{s}, __fmaf_rn(-gs.{z}, {x}, c[{i}]), tot[{i}]);")
                             for i, (s, z, x) in enumerate((("s_lo", "z_lo", "sx0"), ("s_lo", "z_lo", "sx1"), ("s_hi", "z_hi", "sx0"), ("s_hi", "z_hi", "sx1")))], []),
    "an mma that adds in integers": ([], ["-DDECODE_EXACT_MMA"]),
    "column ranges added backwards": ([(KERNEL, "v += src[k * 128u];", "v += src[(KS - 1u - k) * 128u];")], []),
}
# {broken copy: (file, [(function, text, instead)], the fields that may be wrong, the first of them, the cases)}
BROKEN = {
    "K03 drops the zero point": ("k03_linear", [(KERNEL, "const float sx0 = sx[", "const float sx0 = 0.0f * sx[")],
                                 LOGITS | PICKS, "all logits", ALL - {"the largest sums"}),
    "K03 takes row r's scale for r + 8": ("k03_linear", [(KERNEL, "tot[2] += gs.s_hi * (c[2] - gs.z_hi * sx0);", "tot[2] += gs.s_lo * (c[2] - gs.z_hi * sx0);")],
                                          LOGITS | PICKS, "all logits", ALL - {"the largest sums"}),
    "K03 forgets the groups that do not divide": ("k03_linear", [(KERNEL, "g1 = (kp + 1u) * G / KS;", "g1 = g0 + G / KS;")],
                                                  LOGITS | PICKS | {"launches"}, "all logits", UNEVEN),
    "K03 reads four groups of a range": ("k03_linear", [(KERNEL, "gb < g1; gb += 4u", "gb < g0 + 1u; gb += 4u")],
                                         LOGITS | PICKS | {"launches"}, "all logits", LONG),
    "K03 gives rows 2 and up the first two": ("k03_linear", [(KERNEL, "(4u * (r & 7u) + (m >> 1)) * 4u", "(4u * (r & 7u)) * 4u")],
                                              LOGITS | PICKS, "all logits", WINDOWS),
    "K03 ignores the commit row": ("k03_linear", [(KERNEL, "const uint32_t row0 = first_row(p);", "const uint32_t row0 = 0u;")],
                                   {"commit logits", "commit argmax"}, "commit logits", ALL),
    "K03 starts every launch at row 0": ("k03_linear", [(LAUNCHER, "q.x = p.x + (uint64_t)r * p.k;", "q.x = p.x;")],
                                         LOGITS | PICKS, "all logits", {"four rows in two launches"}),
    "K13 does not call K03": ("k13_head", [('SPK_TRY(spk_linear_launch(rt, &l, "K13", true));', "")],
                             LOGITS | PICKS | CTL | {"launches"}, "all logits", ALL),
    "K13 does not apply the shortlist": ("k13_head", [("shortlist ? shortlist[best] : best", "best")], PICKS, "all argmax", ALL - {"no argmax"}),
}
# Every block of K03 also clears the 64 outputs of the next one: right as long as the next one comes later.
OVERLAP = [(KERNEL, "finish_block(p, red, M, row0, blockIdx.x * 64u, tid, nthreads);",
            "finish_block(p, red, M, row0, blockIdx.x * 64u, tid, nthreads);\n"
            "  for (uint32_t i = tid; i < M * 64u; i += nthreads)\n"
            "    if (blockIdx.x * 64u + 64u + i % 64u < p.n) store_out(p, row0 + i / 64u, blockIdx.x * 64u + 64u + i % 64u, 0.0f);")]
UNGUARDED = [(KERNEL, "mine[3] = tot[3];\n  __syncthreads();", "mine[3] = tot[3];")]
LINKS = {"k03_linear": {"spk_linear_launch"}, "k03_batch": {"spk_linear_batch", "spk_linear_batch_takes"}, "k04_fp8": {"spk_linear_fp8", "spk_linear_fp8_takes"}}


class Bench(merged.Bench):
    def __init__(self, folder, sparkplug, pool):
        self.folder, self.kernels, self.pool = folder, sparkplug / l1.CUDA / "kernels", pool
        (folder / "l1").mkdir()
        self.l1 = l1.Bench(folder / "l1", sparkplug)  # for its compiler and the emulator's objects
        self.objects = dict(pool.map(lambda name: (name, self.build(name)), ("k03_linear", "k03_batch", "k04_fp8", "k13_head", "route")))

    def build(self, name, edits=(), tag="", more=()):
        """One object. `edits` change a temporary copy of the consumer's file, each at the one place where its text is."""
        if name not in ("k03_linear", "route"):
            return super().build(name, edits, tag, more=more)
        out, arguments = self.folder / f"{name}{tag}.o", [HERE / "route.cpp"]
        if name == "k03_linear":
            source = self.kernels / "k03_linear.cu"
            if edits:
                text = source.read_text()
                for function, old, new in edits:
                    start = text.index(function)
                    end = text.index("\n}\n", start)
                    if text.count(function) != 1 or text[start:end].count(old) != 1:
                        sys.exit(f"INVALID_CASE: '{old}' is in '{function}' {text[start:end].count(old)} times")
                    text = text[:start] + text[start:end].replace(old, new) + text[end:]
                source = self.folder / f"{name}{tag}.cu"
                source.write_text(text)
            arguments = ["-DREGION=linear_region", f'-DROUTE_SOURCE="{source}"', f'-DSOURCE="{HERE / "decode.inc"}"', HERE.parent / "k03_primitives/kernel.cpp"]
        subprocess.run([*self.l1.compiler, "-Wno-unused-function", "-Wno-unused-variable", *arguments, *more, "-c", "-o", out], check=True)
        return out

    def run(self, program, case, fill, seed, order):
        """(the process, what it wrote), in a folder of its own"""
        with tempfile.TemporaryDirectory(dir=self.folder) as d:
            given, out = Path(d) / "inputs", Path(d) / "out"
            given.write_bytes(case.packed)
            ran = subprocess.run([program, given, out, str(seed), str(fill)], capture_output=True, text=True, timeout=3600,
                                 env={**os.environ, "SPARKPLUG_EMU_BLOCK_ORDER": order})
            return ran, out.read_bytes() if out.exists() else b""


def wrong_fields(want, ran, got):
    """The fields that differ, in order. The log of launches is the last and has no fixed length."""
    if ran.returncode:
        return [f"exit {ran.returncode}: {ran.stderr.strip()}"]
    wrong, at = [], 0
    for name, data in want.items():
        if (got[at:] if name == "launches" else got[at:at + len(data)]) != data:
            wrong.append(name)
        at += len(data)
    return wrong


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
        merged.extract(sys.argv[1], folder / "consumer")
        bench = Bench(folder, folder / "consumer", pool)
        program = bench.program("route")
        if keep:
            keep.mkdir()
            (keep / "route").write_bytes(program.read_bytes())
            (keep / "route").chmod(0o755)
            for name, case in CASES.items():
                (keep / f"{name.replace(' ', '_').replace(',', '')}.inputs").write_bytes(case.packed)

        runs = {(name, fill, seed, order): pool.submit(bench.run, program, CASES[name], fill, seed, order)
                for name in CASES for fill in FILLS for seed in SEEDS for order in ORDERS}
        for name, case in CASES.items():
            bad = {key[1:]: found for key, future in runs.items() if key[0] == name and (found := wrong_fields(want[key[:2]], *future.result()))}
            ks, launches, _ = case.plan()
            report(not bad, f"{name}, {case.v} x {case.k}: rows a launch {[m for m, _ in launches]} and the commit row, column ranges {ks}, "
                            f"sums below 2^{math.log2(case.largest + 1):.2f} units: {len(FILLS) * len(SEEDS) * len(ORDERS)} runs, wrong {bad or 'none'}")

        runs = {(name, order): pool.submit(bench.run, program, case, FILLS[0], SEEDS[0], order) for name, (case, *_) in REFUSED.items() for order in ORDERS}
        for name, (_, what, before) in REFUSED.items():
            done = [runs[name, order].result() for order in ORDERS]
            right = all(ran.returncode == -6 and f"REFUSED: {what} after [{before}] (" in ran.stderr and not out for ran, out in done)
            report(right, f"{name}: exits {[ran.returncode for ran, _ in done]}, {done[0][0].stderr.strip()}")
        for name, (k, v, what) in INVALID.items():
            case = Case(15, 48, 416, 1)
            head = struct.unpack("<8I", case.inputs()[:32])
            size = head[7]
            case.packed = struct.pack("<8I", v, k, *head[2:]) + bytes(size + 4 * k + 4 * v)
            ran, out = bench.run(program, case, FILLS[0], SEEDS[0], ORDERS[0])
            report(ran.returncode == 3 and f"status 4, K13: {what}" in ran.stderr and not out, f"{name}: exit {ran.returncode}, {ran.stderr.strip()}")

        for without, names in LINKS.items():
            linked, _ = bench.link(f"without_{without}", without=without)
            missing = set(re.findall(r"undefined reference to [`'‘](\w+)", linked.stderr))
            report(linked.returncode and missing == names, f"link without {without}.cu: exit {linked.returncode}, missing {sorted(missing)}")
        linked, _ = bench.link("gate", route=bench.build("route", tag="_gate", more=["-DROUTE_LINK_GATE"]))
        missing = set(re.findall(r"undefined reference to [`'‘](\w+)", linked.stderr))
        report(linked.returncode and missing == {"spk_head_q2_screen", "spk_m2_draft_head_screen"},
               f"link without the two refusals: exit {linked.returncode}, missing {sorted(missing)}")

        if options == ["--falsify"]:
            falsify(bench, want, report)
    print("K13 DECODE ROUTE CHANGED" if wrong else "K13 DECODE ROUTE MATCHES")
    return 1 if wrong else 0


def falsify(bench, want, report):
    pool, fill = bench.pool, FILLS[0]

    def copy(tag, file, edits, more=()):
        return pool.submit(lambda: bench.program(f"copy{tag}", **{file: bench.build(file, edits, f"_{tag}", more=more)}))

    def compare(program, order=ORDERS[0], seed=SEEDS[0]):
        runs = {name: pool.submit(bench.run, program, case, fill, seed, order) for name, case in CASES.items()}
        return {name: found for name, future in runs.items() if (found := wrong_fields(want[name, fill], *future.result()))}

    same = {name: copy(f"same{i}", "k03_linear", *what) for i, (name, what) in enumerate(SAME.items())}
    broken = {name: copy(f"broken{i}", *what[:2]) for i, (name, what) in enumerate(BROKEN.items())}
    overlap, unguarded = copy("overlap", "k03_linear", OVERLAP), copy("unguarded", "k03_linear", UNGUARDED)
    anyway = [copy("anyway", "k03_linear", [], ["-DDECODE_ANY_INPUT"]), copy("anyway_fused", "k03_linear", SAME["both products fused"][0], ["-DDECODE_ANY_INPUT"])]
    for name, program in same.items():
        found = compare(program.result())
        report(not found, f"copy '{name}': {found or 'the same bytes in all cases'}")
    for name, program in broken.items():
        *_, fields, first, cases = BROKEN[name]
        found = compare(program.result())
        report(set(found) == cases and all(names[0] == first and set(names) <= fields for names in found.values()), f"broken copy '{name}': {found}")
    for order, cases in {"ascending": set(), "descending": SEVERAL, "seeded:7": SEVERAL}.items():
        found = compare(overlap.result(), order)
        report(set(found) == cases and all(names[0] == "all logits" and set(names) <= LOGITS | PICKS for names in found.values()),
               f"broken copy 'a block clears its successor's outputs', {order}: {found or 'nothing wrong'}")
    case = CASES["eight rows"]
    results = [bench.run(unguarded.result(), case, fill, seed, ORDERS[0]) for seed in SEEDS]
    report(all(wrong_fields(want["eight rows", fill], *result)[0] == "all logits" for result in results) and len({out for _, out in results}) == len(SEEDS),
           f"broken copy 'no barrier before the ranges are added', eight rows: {len({out for _, out in results})} different results for {len(SEEDS)} seeds")
    case = REFUSED["sums that need rounding"][0]
    (one, plain), (two, fused) = (bench.run(program.result(), case, fill, SEEDS[0], ORDERS[0]) for program in anyway)
    at = range(GUARD, GUARD + 4 * case.v * case.rows, 4)
    differ = sum(plain[i:i + 4] != fused[i:i + 4] for i in at)
    report(not one.returncode and not two.returncode and differ,
           f"without that refusal, sums that need rounding: {differ} of {len(at)} logits change when both products are fused")


if __name__ == "__main__":
    sys.exit(main())
