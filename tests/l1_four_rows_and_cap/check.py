#!/usr/bin/env python3
"""Run the device calls of two rows of Sparkplug's tests/m2_l1.rs on the CPU emulator: four_rows_on_the_integer_path and
the_largest_cap_with_more_candidates_than_rescoring_blocks.

  check.py SPARKPLUG_GIT_REPOSITORY [--falsify]
  check.py --predict

The draft head's screen (L1), then the full head (K13, K03) one activation row at a time, on the rows' own tensors: twice
filled, with three seeds and three block orders, every output byte against an oracle, then what the rows assert, on the bytes
that came out. --falsify also builds broken copies: each has to give exactly the bytes that the oracle predicts for it, and fail
exactly the assertions pinned here. --predict compiles and runs nothing: it holds the oracle to its pins. README.md has the limits.
"""
import copy
import hashlib
import math
import os
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from k13_k03_route import check as full  # noqa: E402
from l1_four_rows_and_cap.tensors import f32, fp16, tensors  # noqa: E402
from l1_route import check as l1  # noqa: E402

GUARD, NO_DRAFT, BLOCKS = 512, 0xFFFFFFFF, 128  # BLOCKS: of k_rescore_u4, for an activation row
FILLS, SEEDS, ORDERS = full.FILLS, full.SEEDS, full.ORDERS
LADDER, LOWER = (12, 8, 6, 4, 3, 2), (12, 6, 3, 2)
CONTROL = bytearray(512)
struct.pack_into("<8I", CONTROL, 344, *[7] * 8)  # cand_count, the trunk's: the call has to leave it
FLAGS, COUNTS, PART = 332, 344, 128  # PART: head rows that a process solves at a time
FOUR, CAP = "four rows", "the largest cap"
CASES = {FOUR: dict(v=1024, d=1024, rows=4, cap=64, margin=2.0, seed=14), CAP: dict(v=2048, d=512, rows=2, cap=512, margin=3.0, seed=15)}
# SHA-256 of the tensors and, for each fill, of all expected bytes
FROZEN = {
    (FOUR, "tensors"): "b379042a00c80406574a550bd88de3309c472c1a1f13a04bf091dd03e923f5c6",
    (FOUR, 0xEE): "e2885b4ee5d9439d79fdf1ccd0b0600e8338cdaf4ef4576ae5a884ac97b6dc31",
    (FOUR, 0x11): "27dc00d6f28e531078a7783c8a8bc684100d45ccdc40dc4a236f126cd0b15bab",
    (CAP, "tensors"): "fd953ed0592e2656e4404938a1b74ab48b0d44b5347dac1edc38d0b98472ec6f",
    (CAP, 0xEE): "7fda50fe6b55f714d8bbe0c21f67e6fa4b8aa3d0d3cf3bff4fad10a5a12e082f",
    (CAP, 0x11): "3a15149b58f59e3b52685673a89cce61452cdd3fe55920b518088569e816d9f5",
}
# Four rows find 43, 11, 44 and 19 candidates, the largest cap 103 and 460: 332 of row 1 are not in the blocks' first round.


def packed(values):
    return b"".join(struct.pack("<f", a) for a in values)


class Row(full.Case):
    """A row's tensors, decoded by the layouts' definition (sparkplug-core/src/layouts.rs), not with the code that packed them.
    K03's numbers have two oracles that share no code: solve_row of tests/k13_k03_route, in exact fractions, and rescore here."""

    def __init__(self, data, pool, v, d, rows, cap, margin, seed):
        self.v, self.d, self.rows, self.cap, self.margin, self.data = v, d, rows, cap, margin, data
        self.shortlist = [1000 + 3 * i for i in range(v)]
        self.tiles, self.groups = v // 16, d // 32
        self.split = self.ranges(LADDER)
        stride = -(-self.groups * 296 // 128) * 128
        codes = self.tiles * stride
        params = codes + v * d // 4
        x = params + v * d // 16
        assert len(data) == x + 2 * d * rows
        self.bits = [struct.unpack_from(f"<{d}H", data, x + 2 * d * m) for m in range(rows)]
        self.x = [[full.bf16(b) for b in row] for row in self.bits]
        self.codes, self.zeros, self.scales = ([[0] * n for _ in range(v)] for n in (d, self.groups, self.groups))
        self.q2, self.params = [[0] * d for _ in range(v)], [[None] * (d // 64) for _ in range(v)]
        for t in range(self.tiles):
            for i, word in enumerate(struct.unpack_from(f"<{2 * d}I", data, t * stride)):
                lane = i % 32
                for e in range(8):
                    self.codes[16 * t + lane // 4 + e // 2 % 2 * 8][i // 32 * 16 + e // 4 * 8 + lane % 4 * 2 + e % 2] = word >> 4 * e & 15
            for i, word in enumerate(struct.unpack_from(f"<{d}I", data, codes + 4 * d * t)):
                lane = i % 32
                for e in range(8):
                    row, column = 16 * t + lane // 4 + e // 2 % 2 * 8, i // 32 * 32 + e // 4 * 8 + lane % 4 * 2 + e % 2
                    self.q2[row][column], self.q2[row][column + 16] = word >> 2 * e & 3, word >> 2 * e + 16 & 3
            for g in range(self.groups):
                zeros, = struct.unpack_from("<Q", data, t * stride + self.groups * 288 + g * 8)
                for r, scale in enumerate(struct.unpack_from("<16H", data, t * stride + self.groups * 256 + g * 32)):
                    self.zeros[16 * t + r][g], self.scales[16 * t + r][g] = zeros >> 4 * r & 15, scale
            for g in range(d // 64):
                for r in range(16):
                    self.params[16 * t + r][g] = struct.unpack_from("<2e", data, params + (t * d // 64 * 16 + g * 16 + r) * 4)
        solved = list(pool.map(Row.solve_part, [self.part(lo) for lo in range(0, v, PART)]))
        self.approx, self.exact = ([[a for part in solved for a in part[k][m]] for m in range(rows)] for k in (0, 1))
        self.chosen = [self.select(approx) for approx in self.approx]
        self.cpu = [[self.reference(m, i) for i in chosen] for m, chosen in enumerate(self.chosen)]

    def part(self, lo):
        """The case with PART of its head rows"""
        part = copy.copy(self)
        part.data = b""
        for name in ("codes", "zeros", "scales", "q2", "params"):
            setattr(part, name, getattr(self, name)[lo:lo + PART])
        part.order, part.weights = range(PART // 16), [{}] * PART  # for solve_row, whose own screen is not asked for
        return part

    def solve_part(self):
        """(approximate, exact logits), for each activation row"""
        exact = [self.rescore(m, range(PART)) for m in range(self.rows)]
        for m in range(self.rows):
            assert packed(exact[m]) == packed(self.solve_row(m)[1])
        return [self.screen(m) for m in range(self.rows)], exact

    def ranges(self, ladder):
        """Column ranges of a tile: head_rescore.cuh launch_rescore, k03_linear.cuh u4_ksplit"""
        return next(c for c in ladder if 4 * c <= self.groups and self.tiles * c <= 2304)

    def screen(self, m):
        """Approximate logits: FP32 sums, in column order, of fp16(code step + offset) fp16(x), a product that FP32 holds"""
        x, out = [fp16(a) for a in self.x[m]], []
        for codes, params in zip(self.q2, self.params):
            total = -0.0
            for g, (step, offset) in enumerate(params):
                values = [fp16(f32(f32(q * step) + offset)) for q in range(4)]
                for c in range(64 * g, 64 * g + 64):
                    total = f32(total + values[codes[c]] * x[c])
            out.append(total)
        return out

    def level(self, approx):
        """(the first level whose candidates fit, else the last; its candidates) (l1_draft_screen.rs)"""
        best = max(approx)
        for level in range(6):
            least = f32(best - (self.margin / 2 ** level if level < 5 else 0.0))
            chosen = [i for i, a in enumerate(approx) if a >= least]
            if len(chosen) <= self.cap:
                break
        return level, chosen

    def select(self, approx):
        return self.level(approx)[1][:self.cap]

    def rescore(self, m, wanted, ladder=LADDER):
        """k_linear_u4's and k_rescore_u4's logits of activation row m for the `wanted` head rows: for each range of groups and each
        digit of the activations a chain of FP32 updates, then their sums"""
        split, staged, logits, bits = self.ranges(ladder), [], [], self.bits[m]
        ranges = [range(k * self.groups // split, (k + 1) * self.groups // split) for k in range(split)]
        for g in range(self.groups):
            digits, top = [], max(1, *(b >> 7 & 255 for b in bits[32 * g:32 * g + 32]))
            for b in bits[32 * g:32 * g + 32]:
                e = b >> 7 & 255
                shift = top - max(e, 1)
                whole = ((b & 127 | (128 if e else 0)) << 22) + (1 << shift >> 1) >> shift  # halves away from zero
                whole, two = -whole if b >> 15 else whole, []
                for _ in range(4):  # base 256, from -136 to 119
                    low = (whole + 8) % 16 - 8
                    two.append(low + 16 * (((whole - low) // 16 + 8) % 16 - 8))
                    whole = (whole - two[-1]) // 256
                assert whole == 0
                digits.append(two)
            staged.append((top - 156, digits))
        for i in wanted:
            codes, zeros, scales, total = self.codes[i], self.zeros[i], self.scales[i], 0.0
            for groups in ranges:
                lanes = [0.0] * 4
                for g in groups:
                    exponent, digits = staged[g]
                    scale, weights = full.bf16(scales[g]), [code - zeros[g] for code in codes[32 * g:32 * g + 32]]
                    for t in range(4):  # at most 8 and 16 bits: the product is exact in FP32
                        lanes[t] = f32(lanes[t] + math.ldexp(scale * sum(w * d[t] for w, d in zip(weights, digits)), exponent + 8 * t))
                total = f32(total + f32(f32(lanes[0] + lanes[1]) + f32(lanes[2] + lanes[3])))
            logits.append(total)
        return logits

    def reference(self, m, i):
        """Sparkplug's CPU definition of an exact logit (reference/k13.rs exact_logit): FP32 in column order"""
        total = 0.0
        for g in range(self.groups):
            part = 0.0
            for c in range(32 * g, 32 * g + 32):
                part = f32(part + f32((self.codes[i][c] - self.zeros[i][g]) * self.x[m][c]))
            total = f32(total + f32(full.bf16(self.scales[i][g]) * part))
        return total

    def sizes(self):
        v, m = self.v, self.rows
        return {"L1 approx": 4 * m * (v + 64), "L1 ids": 4 * m * self.cap, "L1 logits": 4 * m * self.cap, "L1 pick": 4 * m, "L1 ctl": 512,
                "full logits": 4 * m * v, "full pick": 4 * m}

    def expected(self, fill, ladder=LADDER, screened=(0, 1, 2, 3), rescored=(0, 1, 2, 3), loop=True, mapped=True):
        """{field: bytes} of route.cpp. The rest is for broken copies: L1's ladder of column ranges; the activation row that each row's
        screen and each row's rescore reads; whether a block goes on to its next candidate; whether L1's pick goes through the shortlist"""
        blank, v, cap = bytes([fill]), self.v, self.cap
        spans = [(b * self.tiles // 64 * 16, (b + 1) * self.tiles // 64 * 16) for b in range(1, 64)]  # the first block's maximum makes way for the count
        data = {name: b"" for name in self.sizes()}
        for m in range(self.rows):
            approx = self.approx[screened[m]]
            chosen, source = self.select(approx), rescored[m]
            exact = [self.exact[source][i] for i in chosen] if ladder == LADDER else self.rescore(source, chosen, ladder)
            n, stored = len(chosen), exact if loop else exact[:BLOCKS]
            data["L1 approx"] += packed(approx) + struct.pack("<I63f", n, *(max(approx[lo:hi]) for lo, hi in spans))
            data["L1 ids"] += struct.pack(f"<{min(n + 1, cap)}I", *(chosen + [NO_DRAFT])[:cap]).ljust(4 * cap, blank)
            data["L1 logits"] += packed(stored).ljust(4 * cap, blank)
            read = stored + [struct.unpack("<f", blank * 4)[0]] * (n - len(stored))
            data["L1 pick"] += struct.pack("<I", self.shortlist[chosen[read.index(max(read))]] if mapped else chosen[read.index(max(read))])
            data["full logits"] += packed(self.exact[m])
            data["full pick"] += struct.pack("<I", self.shortlist[self.exact[m].index(max(self.exact[m]))])
        data["L1 ctl"] = bytes(CONTROL)
        log = [f"k_q2_screen<R> 64,1,1 {32 * -(-(self.tiles // 64) // 2)},1,1 {4 * self.d * self.rows} 0", f"k_q2_select {self.rows},1,1 1024,1,1 0 0",
               f"k_rescore_u4 {min(cap, BLOCKS)},{self.rows},1 {32 * max(self.ranges(ladder), 4)},1,1 0 0", f"k_pick {self.rows},1,1 128,1,1 0 0"]
        log += [f"k_linear_u4 {-(-self.tiles // (24 // self.split))},1,1 768,1,1 {4 * (70 * self.groups + 24 * 80)} {self.tiles * self.groups}",
                "k_head_post 1,1,1 1024,1,1 0 0"] * self.rows
        return {**{name: blank * GUARD + data[name] + blank * GUARD for name in data}, "launches": "".join(line + "\n" for line in log).encode()}

    def asserts(self, out):
        """Which assertions of the test and of its `check` in tests/m2_l1.rs fail on what the program wrote. The Rust stops at the
        first; here a row of activations with other candidates ends, and the rest goes on. The CPU's side is this class."""
        at, got, failed, seen, v, cap = 0, {}, set(), [], self.v, self.cap
        for name, size in self.sizes().items():
            got[name] = struct.unpack_from(f"<{size // 4}{'f' if name.split()[1] in ('approx', 'logits') else 'I'}", out, at + GUARD)
            at += size + 2 * GUARD

        def claim(text, right):
            if not right:
                failed.add(text)

        for m in range(self.rows):
            ids = got["L1 ids"][m * cap:(m + 1) * cap]
            ids = ids[:ids.index(NO_DRAFT) if NO_DRAFT in ids else cap]
            logits, head, cpu = got["L1 logits"][m * cap:m * cap + len(ids)], got["full logits"][m * v:(m + 1) * v], self.cpu[m]
            pick, full_pick = got["L1 pick"][m], got["full pick"][m]
            seen.append(len(ids))
            claim(f"{m} approx", packed(got["L1 approx"][m * (v + 64):m * (v + 64) + v]) == packed(self.approx[m]))
            claim(f"{m} ids", list(ids) == self.chosen[m])
            claim(f"{m} terminator", (len(ids) < cap) == (len(self.chosen[m]) < cap))
            if list(ids) != self.chosen[m]:
                continue
            claim(f"{m} bits", packed(logits) == packed(head[i] for i in ids))
            claim(f"{m} gate", math.sqrt(sum(f32(a - b) ** 2 for a, b in zip(logits, cpu)) / sum(b * b for b in cpu)) <= 2e-3)
            claim(f"{m} pick", pick == self.shortlist[ids[logits.index(max(logits))]])
            first, second = (sorted(cpu, reverse=True) + [-math.inf])[:2]
            if first - second > 1e-3 * max(abs(first), 1.0):
                claim(f"{m} pick of the CPU", pick == self.shortlist[self.chosen[m][cpu.index(first)]])
            if head.index(max(head)) in ids:
                claim(f"{m} pick of the full head", pick == full_pick)
        claim("flags_out", got["L1 ctl"][FLAGS // 4] == 0)
        claim("cand_count", got["L1 ctl"][COUNTS // 4:COUNTS // 4 + 8] == (7,) * 8)
        claim("candidates", any(n > BLOCKS for n in seen) if cap > BLOCKS else all(1 <= n <= cap for n in seen))
        return failed


def at(rows, *claims):
    return {f"{m} {claim}" for m in rows for claim in claims}


CPU, HEAD = "pick of the CPU", "pick of the full head"


LOOP = "i += gridDim.x) {\n    const uint32_t id = ids[i];\n    const uint8_t* tp"
# {broken copy: (change of L1, what `expected` is asked for, {case: the assertions that fail})}. In a case that is not named no
# byte may change.
BROKEN = {
    "L1 takes a lower rung of the ladder": ((l1.RESCORE, "{12u, 8u, 6u, 4u, 3u, 2u}", "{12u, 6u, 3u, 2u}"), {"ladder": LOWER},
                                            {FOUR: at(range(4), "bits"), CAP: at(range(2), "bits")}),
    "every row is rescored with the first row's activations": ((l1.RESCORE, "x = row_at(p.x, p.x_stride, m);", "x = row_at(p.x, p.x_stride, 0u);"),
                                                               {"rescored": (0, 0, 0, 0)},
                                                               {FOUR: at((1, 2, 3), "bits", "gate", CPU, HEAD), CAP: at((1,), "bits", "gate", CPU, HEAD)}),
    "a block rescores one candidate only": ((l1.RESCORE, LOOP, LOOP.replace("i += gridDim.x", "i += n")), {"loop": False},
                                              {CAP: at((1,), "bits", "gate", CPU, HEAD)}),
    "the fourth row is screened with the third's activations": ((l1.L1, "have ? m : 0u", "have ? m - (m == 3u) : 0u"), {"screened": (0, 1, 2, 2)},
                                                                {FOUR: at((3,), "approx", "ids")}),
    "L1 picks past the shortlist": ((l1.L1, "*out = p.shortlist ? p.shortlist[best.id] : best.id;", "*out = best.id;"), {"mapped": False},
                                    {FOUR: at(range(4), "pick", CPU, HEAD), CAP: at(range(2), "pick", HEAD) | at((1,), CPU)}),
}
L1_DONE = "k_q2_screen<R> k_q2_select k_rescore_u4 k_pick"
ROWS_AT_ONCE = f"REFUSED: k_linear_u4_rows<R> after [{L1_DONE}]"
# at_the_draft_heads_shape_the_candidates_carry_the_full_heads_logits: 2,800 tiles leave one range of 96 groups to a warp
DRAFT_HEAD = {1: f"REFUSED: {full.LINE} after []", 2: "REFUSED: k_linear_u4_rows<R> after []"}


def call(v, d, rows, cap, margin, at_once):
    return struct.pack("<4IfI", v, d, rows, cap, margin, at_once)


def inputs(row, at_once=1):
    return call(row.v, row.d, row.rows, row.cap, row.margin, at_once) + row.data + struct.pack(f"<{row.v}I", *row.shortlist) + CONTROL


class Bench(full.Bench):
    """K13, K03 and K04 as tests/k13_k03_route builds them, and this folder's driver in the place of its own"""

    def build(self, name, edits=(), tag="", mma=True, more=()):
        if name != "route":
            return super().build(name, edits, tag, mma, more)
        out = self.folder / f"route{tag}.o"
        made = self.l1.copy(f"route{tag}", edits or None).replace("L1_SOURCE", "L1_COPY")
        subprocess.run([*self.l1.compiler, made, f"-I{HERE.parent / 'k13_k03_route'}", HERE / "route.cpp", "-c", "-o", out], check=True)
        return out

    def broken(self, number, change):
        return self.program(f"broken{number}", route=self.build("route", change, f"_{number}"))

    def call(self, program, given, fill, seed, order="ascending"):
        """(what went wrong or None, the output)"""
        with tempfile.TemporaryDirectory(dir=self.folder) as d:
            (Path(d) / "inputs").write_bytes(given)
            out = Path(d) / "out"
            ran = subprocess.run([program, Path(d) / "inputs", out, str(seed), str(fill)], capture_output=True, text=True, timeout=300,
                                 env={**os.environ, "SPARKPLUG_EMU_BLOCK_ORDER": order})
            return f"exit {ran.returncode}: {ran.stderr.strip()}" if ran.returncode else None, out.read_bytes() if out.exists() else b""


def wrong_fields(want, got):
    wrong, at = set(), 0
    for name, data in want.items():
        part = got[at:] if name == "launches" else got[at:at + len(data)]
        at += len(data)
        if part != data:
            wrong.add(name)
    return wrong


def predictions(rows, want, report):
    """What must hold before anything runs: the pins, the rows' own assertions, and that each broken copy can be seen"""
    for name, row in rows.items():
        report(not row.asserts(b"".join(want[name, FILLS[0]].values())),
               f"{name}: {row.v} x {row.d}, {row.split} ranges of {row.groups // row.split} groups, candidates {[len(c) for c in row.chosen]} at levels "
               f"{[row.level(a)[0] for a in row.approx]}, the oracle meets every assertion of the row")
    out = {}
    for name, (_, asked, fails) in BROKEN.items():
        for case, row in rows.items():
            out[name, case] = made = row.expected(FILLS[0], **asked)
            whole = b"".join(made.values())
            wrong, failed = wrong_fields(want[case, FILLS[0]], whole), row.asserts(whole)
            report(bool(wrong) == (case in fails) and failed == fails.get(case, set()),
                   f"broken copy '{name}', {case}: wrong bytes in {', '.join(sorted(wrong)) or 'nothing'}; fails {sorted(failed)}")
    return out


def main():
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["--falsify"]):
        sys.exit(__doc__)
    falsify, wrong = bool(sys.argv[2:]), 0

    def report(right, text):
        nonlocal wrong
        wrong += not right
        print(f"{'as predicted' if right else 'CHANGED'}: {text}", flush=True)

    with tempfile.TemporaryDirectory() as d, ProcessPoolExecutor(8) as makers, ThreadPoolExecutor(4) as pool:
        rows, want = {}, {}
        for name, case in CASES.items():
            rows[name] = Row(tensors(pool=makers, **{key: case[key] for key in ("v", "d", "rows", "seed")}), makers, **case)
            want.update({(name, fill): rows[name].expected(fill) for fill in FILLS})
            for key, data in {"tensors": rows[name].data, **{fill: b"".join(want[name, fill].values()) for fill in FILLS}}.items():
                digest = hashlib.sha256(data).hexdigest()
                report(FROZEN.get((name, key)) == digest, f"{name}: {key if key == 'tensors' else f'expected bytes, fill {key:#x}'}: {digest}")
        foreseen = predictions(rows, want, report)
        if wrong or sys.argv[1] == "--predict":
            print("INVALID_CASE: the oracle is not at its pins, nothing ran" if wrong else "PREDICTIONS HOLD. Nothing was compiled or run.")
            return 1 if wrong else 0

        folder = Path(d)
        (folder / "consumer").mkdir()
        full.extract(sys.argv[1], folder / "consumer")
        bench = Bench(folder, folder / "consumer", pool)
        built = {name: pool.submit(bench.broken, i, what[0]) for i, (name, what) in enumerate((BROKEN if falsify else {}).items())}
        route = bench.program("route")
        for name, row in rows.items():
            for order in ORDERS:
                runs = [(fill, pool.submit(bench.call, route, inputs(row), fill, seed, order)) for fill in FILLS for seed in SEEDS]
                seen = [(failure or wrong_fields(want[name, fill], got), None if failure else row.asserts(got)) for fill, (failure, got) in ((f, r.result()) for f, r in runs)]
                right = sum(result == (set(), set()) for result in seen)
                report(right == len(seen), f"{name}, {order}: {right} of {len(seen)} runs give every expected byte and meet every assertion of the row"
                       + ("" if right == len(seen) else f": {seen}"))

        refused = {f"{name}, the full head on all {row.rows} rows at once": (inputs(row, row.rows), ROWS_AT_ONCE) for name, row in rows.items()}
        refused.update({f"44800 x 3072, the full head on {n} of its rows": (call(44800, 3072, n, 512, 10.0, n), text) for n, text in DRAFT_HEAD.items()})
        for name, (given, text) in refused.items():
            failure, got = bench.call(route, given, FILLS[0], SEEDS[0])
            report(failure and text in failure and not got, f"{name}: no result, {failure}")

        for name, future in built.items():
            for case, row in rows.items():
                failure, got = bench.call(future.result(), inputs(row), FILLS[0], SEEDS[0])
                failed = None if failure else row.asserts(got)
                report(not failure and not wrong_fields(foreseen[name, case], got) and failed == BROKEN[name][2].get(case, set()),
                       f"broken copy '{name}', {case}: {failure or 'the predicted bytes'}; the row fails at: {', '.join(sorted(failed or ())) or 'nothing'}")
    print("L1 FOUR ROWS AND CAP CHANGED" if wrong else "L1 FOUR ROWS AND CAP MATCH. CPU only. The rows' Rust did not run: no device parity, no coverage.")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
