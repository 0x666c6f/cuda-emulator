#!/usr/bin/env python3
"""Run Sparkplug's draft head screen (L1) on heads that take k_rescore_mma, from its launcher to its pick, on the CPU.

  check.py SPARKPLUG_ROOT [--falsify]

Every case, twice filled, with three seeds and three block orders, against bytes computed here in integers from the
definition, and the calls that have to be refused. --falsify also builds broken copies and checks that each is wrong
where predicted. README.md says what this does and does not show.
"""
import hashlib
import os
import random
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from l1_route import check as l1  # noqa: E402

L1, RESCORE = l1.L1, l1.RESCORE
FILLS, SEEDS, ORDERS, GUARD = (0xEE, 0x11), (1, 2, 3), ("ascending", "descending", "seeded:7"), 512
NO_DRAFT, NUMERIC_FAULT, CONFIDENCE, BLOCKS, INF = 0xFFFFFFFF, 4, 2, 64, float("inf")
FROZEN = {
    "inputs": "0cada410b0f269e31cb775887349df66cea5f2ba7243fec4b748898f6c427522",
    0xEE: "7e7e1115fb316e73749c41fab8cd628a153cc91689189df2cf2c65a94be74703",
    0x11: "0c4b94bd8e06e1eb4712d7b966ff219fbf75c21c421c68305d7cfc3bccf13980",
}


class OutsideDomain(ValueError):
    pass


def f32(value):
    return struct.pack("<f", value)


def bf16(value):
    data = f32(value)
    if data[:2] != b"\0\0":
        raise OutsideDomain(f"{value} is not a BF16 number")
    return data[2:]


class Case:
    """One call, a single entry of 1 to 4 activation rows. Units: activation 1/4, Q2 value 1/4, INT4 scale 1/64. So an
    approximate logit counts 1/16 and an exact one 1/256. While the absolute values of all products of a sum, together,
    stay below 2^24 units, no FP32 operation rounds, in any order, fused or not. exact() requires that; an approximate
    logit has at most d 13 3 units."""

    def __init__(self, seed, v, d, rows, cap, margin, lift=0, infinite=None, draft_index=0, draw=0, flags_in=0):
        rng = random.Random(seed)
        self.v, self.d, self.rows, self.cap, self.margin = v, d, rows, cap, margin
        self.draft_index, self.draw, self.flags_in, self.infinite = draft_index, draw, flags_in, infinite
        self.x = [[rng.randint(-3, 3) for _ in range(d)] for _ in range(rows)]
        self.int4 = [[rng.getrandbits(4) for _ in range(d)] for _ in range(v)]
        self.zero = [[rng.getrandbits(4) for _ in range(d // 32)] for _ in range(v)]
        self.scale = [[rng.choice((1, 3, 5, 7)) << rng.randint(0, 6) + lift for _ in range(d // 32)] for _ in range(v)]
        self.q2 = [[rng.getrandbits(2) for _ in range(d)] for _ in range(v)]
        self.step = [[rng.randint(1, 3) for _ in range(d // 64)] for _ in range(v)]
        self.offset = [[rng.randint(-4, 4) for _ in range(d // 64)] for _ in range(v)]
        self.shortlist = [1000 + 3 * i for i in range(v)]

    def inputs(self):
        """Packed by the layouts' definition (sparkplug-core/src/layouts.rs)"""
        v, d = self.v, self.d
        head, codes, params = b"", [0] * (v * d // 16), []
        for first in range(0, v, 16):
            nibbles = [0] * (2 * d)
            for r in range(16):
                for c in range(d):
                    nibbles[c // 16 * 32 + 4 * (r % 8) + c % 8 // 2] |= self.int4[first + r][c] << 4 * (c % 2 + 2 * (r // 8) + 4 * (c % 16 // 8))
                    word = first // 16 * d + c // 64 * 64 + c % 64 // 32 * 32 + 4 * (r % 8) + c % 8 // 2
                    codes[word] |= self.q2[first + r][c] << 2 * (c % 2 + 2 * (r // 8) + 4 * (c % 16 // 8)) + 16 * (c % 32 // 16)
            part = struct.pack(f"<{2 * d}I", *nibbles)
            part += b"".join(bf16(INF if (first + r, g) == self.infinite else self.scale[first + r][g] / 64) for g in range(d // 32) for r in range(16))
            part += b"".join(struct.pack("<Q", sum(self.zero[first + r][g] << 4 * r for r in range(16))) for g in range(d // 32))
            head += part.ljust(-(-len(part) // 128) * 128, b"\0")
            params += [struct.pack("<2e", self.step[first + r][g] / 4, self.offset[first + r][g] / 4) for g in range(d // 64) for r in range(16)]
        x = b"".join(bf16(value / 4) for row in self.x for value in row)
        return (struct.pack("<4If3I", v, d, self.rows, self.cap, self.margin, self.draft_index, self.draw, self.flags_in)
                + head + struct.pack(f"<{len(codes)}I", *codes) + b"".join(params) + x + struct.pack(f"<{v}I", *self.shortlist))

    def approx(self, m, i):
        """Of head row i, in 1/16"""
        return sum((q * self.step[i][c // 64] + self.offset[i][c // 64]) * a for c, (q, a) in enumerate(zip(self.q2[i], self.x[m])))

    def exact(self, m, i):
        """Sum of scale (code - zero) x of head row i, as a number"""
        total = size = 0
        for g, (scale, zero) in enumerate(zip(self.scale[i], self.zero[i])):
            pairs = [(self.int4[i][c], self.x[m][c]) for c in range(32 * g, 32 * g + 32)]
            inner = sum((w - zero) * a for w, a in pairs)
            if (i, g) == self.infinite:
                if inner == 0:
                    raise OutsideDomain("an infinite scale times 0")
                return INF if inner > 0 else -INF
            total += scale * inner
            size += scale * sum((w + zero) * abs(a) for w, a in pairs)
        if size >= 1 << 24:
            raise OutsideDomain(f"head row {i}: {size} units")
        return total / 256

    def solve(self, m):
        """(approximate logits, candidates, their exact logits) of row m: reference l1_draft_screen.rs"""
        approx = [self.approx(m, i) / 16 for i in range(self.v)]
        for level in range(6):
            least = max(approx) - (self.margin / 2 ** level if level < 5 else 0)
            chosen = [i for i, a in enumerate(approx) if a >= least]
            if len(chosen) <= self.cap:
                break
        chosen = chosen[:self.cap]
        return approx, chosen, [self.exact(m, i) for i in chosen]

    def ranges(self):
        """K03's column ranges per tile of a head this small"""
        return max(ks for ks in (1, 2, 4, 8) if ks <= self.d // 32)

    def expected(self, fill):
        """{field: bytes}"""
        staged = {1: 1, 2: 2, 3: 4, 4: 4}[self.rows]
        launches = [("S", BLOCKS, 1, 32, 4 * self.d * staged), ("C", self.rows, 1, 1024, 0),
                    ("M", min(self.cap, 128), self.rows, 32 * max(4, self.ranges()), 0), ("P", self.rows, 1, 128, 0)]
        log = struct.pack("<I", 4) + b"".join(struct.pack("<5I", ord(k), *rest) for k, *rest in launches)
        blank, tiles = bytes([fill]), self.v // 16
        approx, ids, logits, picks, fault = b"", b"", b"", b"", 0
        for m in range(self.rows):
            rough, chosen, values = self.solve(m)
            # The first of the block maxima makes way for the count.
            spans = [(b * tiles // BLOCKS * 16, (b + 1) * tiles // BLOCKS * 16) for b in range(1, BLOCKS)]
            approx += struct.pack(f"<{self.v}fI63f", *rough, len(chosen), *(max(rough[lo:hi], default=-INF) for lo, hi in spans))
            listed = (chosen + [NO_DRAFT])[:self.cap]
            ids += struct.pack(f"<{len(listed)}I", *listed).ljust(4 * self.cap, blank)
            logits += struct.pack(f"<{len(values)}f", *values).ljust(4 * self.cap, blank)
            best = max(range(len(chosen)), key=lambda i: (values[i], -chosen[i]))
            picks += struct.pack("<I", self.shortlist[chosen[best]])
            fault |= NUMERIC_FAULT if INF in map(abs, values) else 0
        control = bytearray(blank * 512)
        control[188:192] = struct.pack("<I", self.flags_in)
        control[332:336] = struct.pack("<I", 0x100 | fault)
        guard = blank * GUARD
        fields = {"approx": approx, "ids": ids, "logits": logits, "argmax": picks, "ctl": control}
        return {"status": bytes(4), "launches": log, **{name: guard + bytes(data) + guard for name, data in fields.items()}}


# The first two have the shapes, caps and rows of tests/m2_l1.rs one_row_ and four_rows_on_the_tensor_core_path.
FOUR, ONE, MANY, INFINITE = "four rows", "one row", "more candidates than blocks", "an infinite scale"
CASES = {
    FOUR: Case(1, 1024, 576, 4, 64, 64.0),
    ONE: Case(2, 1024, 576, 1, 64, 64.0),
    MANY: Case(3, 256, 192, 2, 200, 18.0),
    INFINITE: Case(4, 48, 192, 3, 64, 4096.0, infinite=(21, 3)),
}
REFUSED = {
    "a head on the 4-bit integer path": (Case(5, 32, 512, 1, 8, 16.0), "k_rescore_u4 (tests/l1_route) ("),
    "a draft with confidence": (Case(5, 32, 192, 1, 8, 16.0, draft_index=3, flags_in=CONFIDENCE), "expf of a draft's confidence ("),
    "a sampled draft": (Case(5, 32, 192, 1, 8, 16.0, draft_index=3, draw=1), "k_pick_draw ("),
}
# {broken copy: (file, text, instead, {case: field of its first wrong byte})}
EVERY = {name: "logits" for name in CASES}
BROKEN = {
    "zero points dropped": (RESCORE, "const float sxm = sx[g];", "const float sxm = 0.0f * sx[g];", EVERY),
    "second k-step takes the columns of the first": (RESCORE, "b[0] = xb[g * 16u + 8u]", "b[0] = xb[g * 16u]", EVERY),
    "tile rows 8 to 15 get those of 0 to 7": (RESCORE, "r < 8u ? tot[0] : tot[2]", "tot[0]", EVERY),
    "their scales too": (RESCORE, "__ldg(scl + r_lo + 8u)", "__ldg(scl + r_lo)", EVERY),
    "column ranges all of one length": (RESCORE, "g1 = (warp + 1u) * G / p.ks;", "g1 = g0 + G / p.ks;", EVERY),
    "a block takes one candidate": (RESCORE, "i += gridDim.x) {\n    const uint32_t id = ids[i];\n    const uint32_t r =",
                                    "i = n) {\n    const uint32_t id = ids[i];\n    const uint32_t r =", {MANY: "logits"}),
    "screen gives row 3 the activations of row 2": (L1, "if constexpr (R > 3) acc[R - 1] = fmaf(wv, xv.w,", "if constexpr (R > 3) acc[R - 1] = fmaf(wv, xv.z,",
                                                    {FOUR: "approx"}),
    "pick reports no fault": (L1, "if (bad && ctl) atomicOr(&ctl->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);\n  const Pick best = block_pick(l, row_at(",
                              "const Pick best = block_pick(l, row_at(", {INFINITE: "ctl"}),
}
# Changes that these cases cannot see
UNSEEN = {
    "all eight B columns get the row": (RESCORE, "(lane >> 2) == 0u ? 0xFFFFFFFFu : 0u", "0xFFFFFFFFu", {}),
    "an update that rounds three times": (RESCORE, "tot[0] = fmaf(s_lo, fmaf(-z_lo, sxm, c[0]), tot[0]);",
                                          "tot[0] = __fadd_rn(__fmul_rn(s_lo, __fsub_rn(c[0], __fmul_rn(z_lo, sxm))), tot[0]);", {}),
}


class Bench(l1.Bench):
    def program(self, name, change=None):
        name = name.replace(" ", "_")
        subprocess.run([*self.compiler, self.copy(name, change), HERE / "route.cpp", *self.common, "-o", self.folder / name], check=True)
        return self.folder / name

    def run(self, program, inputs, fill, seed, order="ascending"):
        """Its own files for each run, so that runs can overlap"""
        with tempfile.TemporaryDirectory(dir=self.folder) as d:
            given, out = Path(d) / "inputs", Path(d) / "out"
            given.write_bytes(inputs)
            ran = subprocess.run([program, given, out, str(seed), str(fill)], capture_output=True, text=True, timeout=300,
                                 env={**os.environ, "SPARKPLUG_EMU_BLOCK_ORDER": order})
            return ran, out.read_bytes() if out.exists() else b""


def main():
    if len(sys.argv) < 2 or sys.argv[2:] not in ([], ["--falsify"]):
        sys.exit(__doc__)
    sparkplug, falsify, wrong = Path(sys.argv[1]).resolve(), bool(sys.argv[2:]), 0
    for name, digest in l1.SOURCES.items():
        if hashlib.sha256((sparkplug / l1.CUDA / name).read_bytes()).hexdigest() != digest:
            sys.exit(f"INVALID_CASE: {name} is not the pinned one")
    inputs = {name: case.inputs() for name, case in CASES.items()}
    want = {(name, fill): case.expected(fill) for name, case in CASES.items() for fill in FILLS}
    for key in ("inputs", *FILLS):
        data = b"".join(inputs.values()) if key == "inputs" else b"".join(b"".join(want[name, key].values()) for name in CASES)
        if hashlib.sha256(data).hexdigest() != FROZEN.get(key):
            sys.exit(f"INVALID_CASE: {key if key == 'inputs' else hex(key)} has digest {hashlib.sha256(data).hexdigest()}, not the frozen one")

    def report(right, text):
        nonlocal wrong
        wrong += not right
        print(f"{'as predicted' if right else 'CHANGED'}: {text}")

    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(4) as pool:
        bench = Bench(Path(d), sparkplug)
        program = bench.program("route")
        runs = {(name, order): [(fill, pool.submit(bench.run, program, inputs[name], fill, seed, order)) for fill in FILLS for seed in SEEDS]
                for name in CASES for order in ORDERS}
        for (name, order), futures in runs.items():
            found = set()
            for fill, future in futures:
                ran, got = future.result()
                found.add(f"exit {ran.returncode}: {ran.stderr.strip()}" if ran.returncode else l1.first_wrong(want[name, fill], got) or "equal")
            counts = [len(CASES[name].solve(m)[1]) for m in range(CASES[name].rows)]
            report(found == {"equal"}, f"{name}, {order}, {len(futures)} runs, candidates {counts}: {', '.join(sorted(found))}")

        for name, (case, what) in REFUSED.items():
            for seed, future in [(seed, pool.submit(bench.run, program, case.inputs(), FILLS[0], seed)) for seed in SEEDS]:
                ran, got = future.result()
                report(ran.returncode == -6 and f"l1_mma_route: REFUSED: {what}" in ran.stderr and not got,
                       f"{name}, seed {seed}: exit {ran.returncode}, {ran.stderr.strip()}")
        try:
            Case(1, 48, 576, 1, 64, 4096.0, lift=4).expected(FILLS[0])
            report(False, "scales 16 times larger were taken")
        except OutsideDomain as error:
            report(True, f"scales 16 times larger: no expected bytes, {error}")

        changes = {**BROKEN, **UNSEEN} if falsify else {}
        built = {name: pool.submit(bench.program, name, change[:3]) for name, change in changes.items()}
        for name, future in built.items():
            broken, found = future.result(), {}
            for case, run in {case: pool.submit(bench.run, broken, inputs[case], FILLS[0], SEEDS[0]) for case in CASES}.items():
                ran, got = run.result()
                field = f"exit {ran.returncode}: {ran.stderr.strip()}" if ran.returncode else l1.first_wrong(want[case, FILLS[0]], got)
                if field:
                    found[case] = field
            report(found == changes[name][3], f"{'cannot see' if name in UNSEEN else 'broken copy'} '{name}': first wrong field {found}")
    print("L1 MMA ROUTE CHANGED" if wrong else "L1 MMA ROUTE MATCHES. Synthetic CPU cases only. No device parity and no production coverage.")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
