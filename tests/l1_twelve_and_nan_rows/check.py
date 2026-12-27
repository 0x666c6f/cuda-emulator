#!/usr/bin/env python3
"""Run the device calls of two rows of Sparkplug's tests/m2_l1.rs on the CPU emulator: one_row_on_the_integer_path_with_
twelve_column_ranges and a_nan_row_proposes_nothing_and_a_zero_row_ties_everywhere.

  check.py SPARKPLUG_GIT_REPOSITORY [--falsify]
  check.py --predict

The draft head's screen (L1), then the full head (K13, K03) one activation row at a time, on the rows' own tensors: twice
filled, with three seeds and three block orders, every output byte against an oracle, then what the rows assert, on the bytes
that came out. --falsify also builds broken copies: each has to give exactly the bytes that the oracle predicts for it, and fail
exactly the assertions pinned here. --predict compiles and runs nothing: it holds the oracle to its pins. README.md has the limits.
"""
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
from l1_route import check as l1  # noqa: E402
from l1_twelve_and_nan_rows.tensors import f32, fp16, tensors  # noqa: E402

GUARD, NO_DRAFT, NAN = 512, 0xFFFFFFFF, math.nan
FILLS, SEEDS, ORDERS = full.FILLS, full.SEEDS, full.ORDERS
LADDER = 12, 8, 6, 4, 3, 2
CONTROL = bytearray(512)
struct.pack_into("<8I", CONTROL, 344, *[7] * 8)  # cand_count, the trunk's: the call has to leave it
FLAGS, COUNTS, NUMERIC_FAULT = 332, 344, l1.NUMERIC_FAULT
TWELVE, NAN_ROW = "twelve column ranges", "a NaN row and a zero row"
CASES = {TWELVE: dict(v=256, d=1536, rows=1, cap=32, margin=1.5, seed=12, shortlist=False),
         NAN_ROW: dict(v=256, d=512, rows=3, cap=16, margin=2.0, seed=17, nan_row=1, zero_row=2)}
# SHA-256 of the tensors and, for each fill, of all expected bytes
FROZEN = {
    (TWELVE, "tensors"): "b28fbbcd0e857aa63857c9f200af2c17b3f86ceba3a7b510ff2702e179ce55f2",
    (TWELVE, 0xEE): "487083e0f566de7cbe3fcda6a03eb931050b85476421508ba8c54107705ff7bc",
    (TWELVE, 0x11): "e0a6dc48f552ed00df11a35faf1ecc256ab5c3ffa5492355d9944a7356370986",
    (NAN_ROW, "tensors"): "013d0cf9b51e797b0d8d0e83c8e18198bee00c62ce927e240477442268cb8642",
    (NAN_ROW, 0xEE): "a49bf5532d57b03d0a62b631ac2264ee4cdabafb8d3d10a871091876b8ad813e",
    (NAN_ROW, 0x11): "a2607cdc4f88d24f7ed1dec8b6b85bc5e792036d3e2e90ef4b8cd16971bcb376",
}


def packed(values):
    return b"".join(b"\0\0\xc0\x7f" if a != a else struct.pack("<f", a) for a in values)


class Row(full.Case):
    """A row's tensors, decoded by the layouts' definition (sparkplug-core/src/layouts.rs), not with the code that packed them.
    K03's numbers have two oracles that share no code: solve_row of tests/k13_k03_route, in exact fractions, and rescore here."""

    def __init__(self, data, v, d, rows, cap, margin, seed, shortlist=True, nan_row=None, zero_row=None):
        self.v, self.d, self.rows, self.cap, self.margin, self.mapped, self.data = v, d, rows, cap, margin, shortlist, data
        self.shortlist = [1000 + 3 * i for i in range(v)]
        self.tiles, self.groups = v // 16, d // 32
        self.split = self.ranges(LADDER)
        stride = -(-self.groups * 296 // 128) * 128
        codes = self.tiles * stride
        params = codes + v * d // 4
        x = params + v * d // 16
        assert len(data) == x + 2 * d * rows
        self.order, self.weights = range(self.tiles), [{}] * v  # solve_row's own screen is not asked for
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
        self.approx, self.exact = [self.screen(m) for m in range(rows)], self.rescore()
        for m in range(rows):
            assert packed(self.exact[m]) == packed(self.solve_row(m)[1])
        self.chosen = [self.select(approx) for approx in self.approx]
        self.cpu = [[self.reference(m, i) for i in chosen] for m, chosen in enumerate(self.chosen)]

    def ranges(self, ladder):
        """Column ranges of a tile: head_rescore.cuh launch_rescore, k03_linear.cuh u4_ksplit"""
        return next(c for c in ladder if 4 * c <= self.groups and self.tiles * c <= 2304)

    def screen(self, m):
        """Approximate logits: FP32 sums, in column order, of fp16(code step + offset) fp16(x), a product that FP32 holds"""
        if any(a != a for a in self.x[m]):
            return [NAN] * self.v
        x, out = [fp16(a) for a in self.x[m]], []
        for codes, params in zip(self.q2, self.params):
            total = -0.0
            for g, (step, offset) in enumerate(params):
                values = [fp16(f32(f32(q * step) + offset)) for q in range(4)]
                for c in range(64 * g, 64 * g + 64):
                    total = f32(total + values[codes[c]] * x[c])
            out.append(total)
        return out

    def select(self, approx):
        """Candidates of the first level that fits, else the lowest ids of the last (l1_draft_screen.rs)"""
        best = max((a for a in approx if a == a), default=-math.inf)
        for level in range(6):
            least = f32(best - (self.margin / 2 ** level if level < 5 else 0.0))
            chosen = [i for i, a in enumerate(approx) if a >= least]
            if len(chosen) <= self.cap:
                break
        return chosen[:self.cap]

    def rescore(self, ladder=None, last=True):
        """k_linear_u4's and k_rescore_u4's logits of every head row, or those of a broken copy: for each range of groups and each
        digit of the activations a chain of FP32 updates, then their sums. `last`: is the last range added?"""
        split, out = self.ranges(ladder or LADDER), []
        ranges = [range(k * self.groups // split, (k + 1) * self.groups // split) for k in range(split)]
        for bits in self.bits:
            if any(b & 0x7F80 == 0x7F80 for b in bits):
                out.append([NAN] * self.v)
                continue
            staged, logits = [], []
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
            for codes, zeros, scales in zip(self.codes, self.zeros, self.scales):
                total = 0.0
                for groups in ranges if last else ranges[:-1]:
                    lanes = [0.0] * 4
                    for g in groups:
                        exponent, digits = staged[g]
                        scale, weights = full.bf16(scales[g]), [code - zeros[g] for code in codes[32 * g:32 * g + 32]]
                        for t in range(4):  # at most 8 and 16 bits: the product is exact in FP32
                            lanes[t] = f32(lanes[t] + math.ldexp(scale * sum(w * d[t] for w, d in zip(weights, digits)), exponent + 8 * t))
                    total = f32(total + f32(f32(lanes[0] + lanes[1]) + f32(lanes[2] + lanes[3])))
                logits.append(total)
            out.append(logits)
        return out

    def reference(self, m, i):
        """Sparkplug's CPU definition of an exact logit (reference/k13.rs exact_logit): FP32 in column order"""
        total = 0.0
        for g in range(self.groups):
            part = 0.0
            for c in range(32 * g, 32 * g + 32):
                part = f32(part + f32((self.codes[i][c] - self.zeros[i][g]) * self.x[m][c]))
            total = f32(total + f32(full.bf16(self.scales[i][g]) * part))
        return total

    def name(self, i):
        """What a pick stores for head row i"""
        return self.shortlist[i] if self.mapped else i

    def sizes(self):
        v, m = self.v, self.rows
        return {"L1 approx": 4 * m * (v + 64), "L1 ids": 4 * m * self.cap, "L1 logits": 4 * m * self.cap, "L1 pick": 4 * m, "L1 ctl": 512,
                "full logits": 4 * m * v, "full pick": 4 * m}

    def expected(self, fill, l1={}, k03={}, leak=False, fault=True, counts=False):
        """{field: bytes} of route.cpp. The rest is for broken copies: what rescore is asked on each side; whether a row takes the
        NaN of the row before it for its own; whether an empty row raises the fault; whether counts go to the trunk's cand_count"""
        exact, head = (self.rescore(**change) if change else self.exact for change in (l1, k03))
        blank, v, cap = bytes([fill]), self.v, self.cap
        spans = [(b * self.tiles // 64 * 16, (b + 1) * self.tiles // 64 * 16) for b in range(1, 64)]  # the first block's maximum makes way for the count
        data, control = {name: b"" for name in self.sizes()}, bytearray(CONTROL)
        for m, approx in enumerate(self.approx):
            chosen = [i for i in self.chosen[m] if not (leak and m and self.approx[m - 1][i] != self.approx[m - 1][i])]
            n = len(chosen)
            data["L1 approx"] += packed(approx) + struct.pack("<I63f", n, *(max((a for a in approx[lo:hi] if a == a), default=-math.inf) for lo, hi in spans))
            data["L1 ids"] += struct.pack(f"<{min(n + 1, cap)}I", *(chosen + [NO_DRAFT])[:cap]).ljust(4 * cap, blank)
            data["L1 logits"] += packed(exact[m][i] for i in chosen).ljust(4 * cap, blank)
            data["L1 pick"] += struct.pack("<I", self.name(max(chosen, key=lambda i: (exact[m][i], -i))) if n else NO_DRAFT)
            if not n and fault:
                struct.pack_into("<I", control, FLAGS, NUMERIC_FAULT)
            if n and counts:
                struct.pack_into("<I", control, COUNTS + 4 * m, n)
            data["full logits"] += packed(head[m])
            data["full pick"] += struct.pack("<I", self.name(0 if head[m][0] != head[m][0] else head[m].index(max(head[m]))))
        data["L1 ctl"] = bytes(control)
        split, screened = self.ranges(l1.get("ladder", LADDER)), {1: 1, 2: 2, 3: 4, 4: 4}[self.rows]
        log = [f"k_q2_screen<R> 64,1,1 32,1,1 {4 * self.d * screened} 0", f"k_q2_select {self.rows},1,1 1024,1,1 0 0",
               f"k_rescore_u4 {cap},{self.rows},1 {32 * max(split, 4)},1,1 0 0", f"k_pick {self.rows},1,1 128,1,1 0 0"]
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
            claim(f"row {m}: approx", packed(got["L1 approx"][m * (v + 64):m * (v + 64) + v]) == packed(self.approx[m]))
            claim(f"row {m}: ids", list(ids) == self.chosen[m])
            claim(f"row {m}: terminator", (len(ids) < cap) == (len(self.chosen[m]) < cap))
            if list(ids) != self.chosen[m]:
                continue
            claim(f"row {m}: bits of the full head", packed(logits) == packed(head[i] for i in ids))
            size = sum(b * b for b in cpu)
            claim(f"row {m}: gate against the CPU", math.sqrt(sum(f32(a - b) ** 2 for a, b in zip(logits, cpu)) / (size or 1.0)) <= 2e-3)
            claim(f"row {m}: pick", pick == (self.name(ids[logits.index(max(logits))]) if ids else NO_DRAFT))
            first, second = (sorted(cpu, reverse=True) + [-math.inf] * 2)[:2]
            if len(cpu) < 2 or first - second > 1e-3 * max(abs(first), 1.0):
                claim(f"row {m}: pick of the CPU", pick == (self.name(self.chosen[m][cpu.index(first)]) if cpu else NO_DRAFT))
            if ids and full_pick != NO_DRAFT and head.index(max(head)) in ids:
                claim(f"row {m}: pick of the full head", pick == full_pick)
        claim("flags_out", got["L1 ctl"][FLAGS // 4] == (0 if all(self.chosen) else NUMERIC_FAULT))
        claim("cand_count", got["L1 ctl"][COUNTS // 4:COUNTS // 4 + 8] == (7,) * 8)
        if self.rows == 3:
            claim("candidates (0, 16)", seen[1:] == [0, 16])
        return failed


BITS, GATE = "row 0: bits of the full head", "row 0: gate against the CPU"
L1_LAST = (l1.RESCORE, "for (uint32_t k = 0; k < p.ks; k++) v = __fadd_rn(v, ", "for (uint32_t k = 0; k + 1u < p.ks; k++) v = __fadd_rn(v, ")
K03_LAST = {"k03_linear": ("for (uint32_t k = 0; k < KS; k++) v += part", "for (uint32_t k = 0; k + 1u < KS; k++) v += part")}
FAULT = "if (ctl) atomicOr(&ctl->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT);"
PICK = "if (tid == 0) *out = p.shortlist ? p.shortlist[best.id] : best.id;"
SHORT = {"last": False}
# {broken copy: (change of L1, {file: change}, what `expected` is asked for, {case: the assertions that fail})}. A case that is
# not named must not change by a byte.
BROKEN = {
    "L1 leaves out the last column range": (L1_LAST, {}, {"l1": SHORT},
                                            {TWELVE: {BITS, GATE, "row 0: pick of the CPU", "row 0: pick of the full head"}, NAN_ROW: {BITS, GATE}}),
    "L1 and K03 leave out the last column range": (L1_LAST, K03_LAST, {"l1": SHORT, "k03": SHORT},
                                                      {TWELVE: {GATE, "row 0: pick of the CPU"}, NAN_ROW: {GATE}}),
    "L1 with eight ranges for twelve": ((l1.RESCORE, "{12u, 8u, 6u,", "{8u, 6u,"), {}, {"l1": {"ladder": LADDER[1:]}}, {TWELVE: {BITS}}),
    "a NaN row's empty mask reaches the next row": (
        (l1.L1, "cnt[j] += (uint32_t)(x >= th[j]);", "cnt[j] += (uint32_t)(x >= th[j] && !(m && isnan(row_at(p.approx, p.approx_stride, m - 1u)[i])));"),
        {}, {"leak": True}, {NAN_ROW: {"row 2: ids", "row 2: terminator", "candidates (0, 16)"}}),
    "an empty row raises no fault": ((l1.L1, f"p.draft_index)) *confidence = 0.0f;\n      {FAULT}", "p.draft_index)) *confidence = 0.0f;"), {}, {"fault": False},
                                     {NAN_ROW: {"flags_out"}}),
    "L1 counts in the trunk's place": ((l1.L1, PICK, PICK + "\n  if (tid == 0 && ctl) ctl->cand_count[m] = n;"), {}, {"counts": True},
                                       {TWELVE: {"cand_count"}, NAN_ROW: {"cand_count"}}),
}
REFUSAL = "REFUSED: k_linear_u4_rows<R> after [k_q2_screen<R> k_q2_select k_rescore_u4 k_pick]"


def inputs(row, at_once=1):
    return struct.pack("<4If2I", row.v, row.d, row.rows, row.cap, row.margin, row.mapped, at_once) + row.data + struct.pack(f"<{row.v}I", *row.shortlist) + CONTROL


class Bench(full.Bench):
    """K13, K03 and K04 as tests/k13_k03_route builds them, and this folder's driver in the place of its own"""

    def build(self, name, edits=(), tag="", mma=True, more=()):
        if name != "route":
            return super().build(name, edits, tag, mma, more)
        out = self.folder / f"route{tag}.o"
        made = self.l1.copy(f"route{tag}", edits or None).replace("L1_SOURCE", "L1_COPY")
        subprocess.run([*self.l1.compiler, made, f"-I{HERE.parent / 'k13_k03_route'}", HERE / "route.cpp", "-c", "-o", out], check=True)
        return out

    def broken(self, number, change, others):
        built = {name: self.build(name, [edit], f"_{number}") for name, edit in others.items()}
        return self.program(f"broken{number}", route=self.build("route", change, f"_{number}"), **built)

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
               f"{name}: {row.v} x {row.d}, {row.split} ranges of {row.groups // row.split} groups, candidates {row.chosen}, the oracle meets every assertion of the row")
    out = {}
    for name, (_, _, asked, fails) in BROKEN.items():
        for case, row in rows.items():
            out[name, case] = made = row.expected(FILLS[0], **asked)
            whole = b"".join(made.values())
            wrong, failed = wrong_fields(want[case, FILLS[0]], whole), row.asserts(whole)
            if asked.get("l1") == SHORT:  # every candidate's logit has to move, or the row could miss it
                short = row.rescore(**SHORT)
                moved = [row.exact[m][i] != short[m][i] for m, chosen in enumerate(row.chosen) if any(row.x[m]) for i in chosen]
                report(moved and all(moved), f"without the last range, {case}: {sum(moved)} of {len(moved)} candidates' logits must move")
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

    with tempfile.TemporaryDirectory() as d, ProcessPoolExecutor(4) as makers, ThreadPoolExecutor(4) as pool:
        rows, want = {}, {}
        for name, case in CASES.items():
            shape = {key: value for key, value in case.items() if key in ("v", "d", "rows", "seed", "nan_row", "zero_row")}
            rows[name] = Row(tensors(pool=makers, **shape), **case)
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
        built = {name: pool.submit(bench.broken, i, *what[:2]) for i, (name, what) in enumerate((BROKEN if falsify else {}).items())}
        route = bench.program("route")
        for name, row in rows.items():
            for order in ORDERS:
                runs = [(fill, pool.submit(bench.call, route, inputs(row), fill, seed, order)) for fill in FILLS for seed in SEEDS]
                seen = [(failure or wrong_fields(want[name, fill], got), None if failure else row.asserts(got)) for fill, (failure, got) in ((f, r.result()) for f, r in runs)]
                right = sum(result == (set(), set()) for result in seen)
                report(right == len(seen), f"{name}, {order}: {right} of {len(seen)} runs give every expected byte and meet every assertion of the row"
                       + ("" if right == len(seen) else f": {seen}"))

        said = [bench.call(route, inputs(rows[NAN_ROW], 3), FILLS[0], seed) for seed in SEEDS]
        report(all(failure and REFUSAL in failure and not got for failure, got in said), f"the full head on three rows at once: no result, {said[0][0]}")

        for name, future in built.items():
            for case, row in rows.items():
                failure, got = bench.call(future.result(), inputs(row), FILLS[0], SEEDS[0])
                failed = None if failure else row.asserts(got)
                report(not failure and not wrong_fields(foreseen[name, case], got) and failed == BROKEN[name][3].get(case, set()),
                       f"broken copy '{name}', {case}: {failure or 'the predicted bytes'}; the row fails at: {', '.join(sorted(failed or ())) or 'nothing'}")
    print("L1 TWELVE AND NAN ROWS CHANGED" if wrong else "L1 TWELVE AND NAN ROWS MATCH. CPU only. The rows' Rust did not run: no device parity, no coverage.")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
