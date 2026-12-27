#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run a batch of head screens in one call and entry by entry on the CPU, and hold both to bytes worked out here.

  check.py SPARKPLUG_ROOT [--freeze]

Sparkplug's screen of the main head (k13_screen.cu) and of the drafter's (l1_draft_screen.cu), at the shapes of two tests
in its tests/batch.rs, three runs each, and eight broken copies, each of which has to be wrong at the predicted places and
nowhere before them. --freeze builds and runs nothing: it prints the digests, candidates and predictions of the expected
bytes. README.md says what this does and does not show.
"""
import hashlib
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from operator import mul
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from l1_mma_route import check as mma  # noqa: E402
from l1_route import check as l1  # noqa: E402

K13, L1, RESCORE = "k13_screen.cu", l1.L1, l1.RESCORE
SOURCES = {
    **l1.SOURCES,
    "kernels/k13_head.cu": "d6021ed55c42f3321c19192053510aa88009645278ea68eb01e00abe48ffcdb5",
    "kernels/k13_screen.cu": "17bb93ca61ec2149691b82428ebf91e4ec80dd18158c68dd36ae19ddefb737d5",
}
RUNS = ((0xEE, 1, "ascending"), (0x11, 2, "descending"), (0xEE, 3, "seeded:7"))  # fill, seed of the lanes, order of the blocks
GUARD, CAP, NO_DRAFT, OVERFLOW, FAULT, INF, NAN = 4096, 256, 0xFFFFFFFF, 1, 4, float("inf"), float("nan")
ZERO_ROW, NAN_ROW, WIDE_ROW = 1, 4, 5


class Screen:
    """A head, activation rows and the calls over the first of them. Units as in tests/l1_mma_route: activation 1/4, Q2 value
    1/4, INT4 scale 1/64, so that nothing on the way to a logit rounds."""

    def __init__(self, name, source, seed, v, d, shapes, margin, min_rank, shifts, bad):
        self.name, self.source, self.v, self.d, self.shapes, self.margin, self.min_rank = name, source, v, d, shapes, margin, min_rank
        self.draft = source == L1
        self.rows = max(entries * e for entries, e in shapes)
        case = self.case = mma.Case(seed, v, d, self.rows, CAP, margin)
        rng = random.Random(seed + 100)
        case.scale = [[rng.choice((1, 3, 5, 7)) << rng.randint(0, shifts) for _ in range(d // 32)] for _ in range(v)]
        case.scale[bad[0]][bad[1]] = NAN
        case.shortlist = [5 * i + 1 for i in range(v)]
        case.x[ZERO_ROW] = [0] * d
        case.x[NAN_ROW][77] = NAN
        for c in range(7, d, 128):  # eight binades above the rest of its group
            case.x[WIDE_ROW][c] = 256 * rng.choice((-3, -2, -1, 1, 2, 3))
        self.weights, self.answers = {}, None

    def inputs(self):
        tensors = self.case.inputs()[32:]
        shapes = b"".join(struct.pack("<2I", *shape) for shape in self.shapes)
        return struct.pack("<4If3I", self.v, self.d, CAP, self.min_rank, self.margin, len(self.shapes), self.rows, 0) + shapes + tensors

    def exact(self, x, i):
        """The sum of scale (code - zero) x over the columns of head row i"""
        case = self.case
        if i not in self.weights:
            scale, zero = ([value for value in values[i] for _ in range(32)] for values in (case.scale, case.zero))
            self.weights[i] = ([s * (w - z) for s, w, z in zip(scale, case.int4[i], zero)], [s * (w + z) for s, w, z in zip(scale, case.int4[i], zero)])
        signed, size = self.weights[i]
        # Of the drafter 9/4 of it: a pair of signed base-16 digits of an activation can be that much larger than the activation.
        if sum(map(mul, size, map(abs, x))) * (9 if self.draft else 4) >= 4 << 24:
            raise mma.OutsideDomain(f"head row {i}")
        return sum(map(mul, signed, x)) / 256

    def solve(self):
        """Of every activation row: approximate logits, candidates in order, their exact logits, whether more than the cap passed"""
        if self.answers:
            return self.answers
        case, self.answers = self.case, []
        values = [[q * case.step[i][c // 64] + case.offset[i][c // 64] for c, q in enumerate(row)] for i, row in enumerate(case.q2)]
        for x in case.x:
            if any(a != a for a in x):
                self.answers.append(([NAN] * self.v, [], [], False))
                continue
            approx = [sum(map(mul, w, x)) / 16 for w in values]
            if self.draft:
                for level in range(6):
                    least = max(approx) - (self.margin / 2 ** level if level < 5 else 0)
                    chosen = [i for i, a in enumerate(approx) if a >= least]
                    if len(chosen) <= CAP:
                        break
                over = False
            else:
                ranked = sorted(range(self.v), key=lambda i: (-approx[i], i))
                chosen = ranked[:max(self.min_rank, sum(a >= max(approx) - self.margin for a in approx))]
                over = len(chosen) > CAP
            chosen = chosen[:CAP]
            self.answers.append((approx, chosen, [self.exact(x, i) for i in chosen], over))
        return self.answers

    def launches(self, rows):
        """Of one call: kernel, grid, threads and shared bytes, by the launchers' plans"""
        tiles, staged = self.v // 16, {1: 1, 2: 2, 3: 4, 4: 4}
        if self.draft:
            chunks = [min(4, rows - r) for r in range(0, rows, 4)]
            return [("S", 64, 1, 32, 4 * self.d * staged[n]) for n in chunks] + [("C", rows, 1, 1024, 0), ("U", 128, rows, 384, 0), ("P", rows, 1, 128, 0)]
        if rows <= 4:
            screen = ("S", -(-tiles // 60), 1, 480, 4 * self.d * staged[rows])
        else:
            block, warps = next((b, w) for b, w in ((8, 12), (12, 12), (16, 12), (24, 8), (32, 8)) if rows <= b)
            window = self.d if block <= 16 else -(-self.d // 2 // 64) * 64
            screen = ("R", -(-tiles // 8), 1, 32 * warps, (window + warps) * 4 * block)
        return [screen, ("C", 16, rows, 1024, 0), ("O", rows, 1, 1024, 0), ("M", 128, rows, 256, 0)]

    def pick(self, chosen, logits):
        """The largest logit, ties to the lower id; a first candidate that is no number stays"""
        if not chosen:
            return NO_DRAFT
        best = 0 if logits[0] != logits[0] else max((i for i, a in enumerate(logits) if a == a), key=lambda i: (logits[i], -chosen[i]))
        return self.case.shortlist[chosen[best]]

    def controls(self, entries, e, approx_fault=None, logit_fault=None):
        """The control block of every entry; the two arguments name another entry than the row's own for a fault"""
        own = lambda m: m // e  # noqa: E731
        flags = [OVERFLOW if self.draft else 0] * entries
        counts = [[77] * 8 for _ in range(entries)]
        for m, (_, chosen, logits, over) in enumerate(self.solve()[:entries * e]):
            flags[m // e] |= OVERFLOW if over else 0
            flags[(approx_fault or own)(m)] |= FAULT if not chosen else 0
            flags[(logit_fault or own)(m)] |= FAULT if any(not math.isfinite(a) for a in logits) else 0
            if not self.draft:
                counts[m // e][m % e] = len(chosen)
        blocks = []
        for i in range(entries):
            block = bytearray(512)
            struct.pack_into("<Q", block, 8, 100 + i)
            struct.pack_into("<I", block, 332, flags[i])
            struct.pack_into("<8I", block, 344, *counts[i])
            blocks.append(bytes(block))
        return blocks

    def expected(self, entries, e, alone, fill):
        """{field: (guard bytes, [bytes of a row or entry])}"""
        blank, rows = bytes([fill]), entries * e
        log = self.launches(e) * entries if alone else self.launches(rows)
        fields = {"launches": (0, [struct.pack("<I", len(log)), *(struct.pack("<5I", ord(k), *rest) for k, *rest in log)]),
                  "approx": (GUARD, []), "ids": (GUARD, []), "logits": (GUARD, [])}
        for approx, chosen, logits, _ in self.solve()[:rows]:
            data = b"".join(b"\0\0\xc0\x7f" if a != a else struct.pack("<f", a) for a in approx)
            if self.draft:  # the first of the block maxima makes way for the count
                tiles = self.v // 16
                spans = [approx[b * tiles // 64 * 16:(b + 1) * tiles // 64 * 16] for b in range(1, 64)]
                data += struct.pack("<I63f", len(chosen), *(max((a for a in span if a == a), default=-INF) for span in spans))
            fields["approx"][1].append(data)
            listed = (chosen + [NO_DRAFT] * self.draft)[:CAP]
            fields["ids"][1].append(struct.pack(f"<{len(listed)}I", *listed).ljust(4 * CAP, blank))
            fields["logits"][1].append(b"".join(b"\0\0\xc0\x7f" if a != a else struct.pack("<f", a) for a in logits).ljust(4 * CAP, blank))
        if self.draft:
            fields["picks"] = (GUARD, [struct.pack("<I", self.pick(chosen, logits)).ljust(512, blank) for _, chosen, logits, _ in self.solve()[:rows]])
        fields["ctl"] = (GUARD, self.controls(entries, e))
        return fields

    def places(self, fill, output):
        """{shape: [first wrong place of the joint call, of the calls entry by entry]}, None where nothing is wrong"""
        at, found, blank = 0, {}, bytes([fill])
        for shape in self.shapes:
            found[shape] = []
            for alone in (False, True):
                first = None
                for field, (guard, parts) in self.expected(*shape, alone, fill).items():
                    for name, part in ((f"{field} guard", blank * guard), *((f"{field} {i}", part) for i, part in enumerate(parts)), (f"{field} guard", blank * guard)):
                        if output[at:at + len(part)] != part:
                            first = first or name
                        at += len(part)
                found[shape].append(first)
        if at != len(output):
            raise ValueError(f"{len(output)} bytes of output, not {at}")
        return found

    def digest(self, fill):
        data = hashlib.sha256()
        for shape in self.shapes:
            for alone in (False, True):
                for guard, parts in self.expected(*shape, alone, fill).values():
                    data.update(bytes([fill]) * guard + b"".join(parts) + bytes([fill]) * guard)
        return data.hexdigest()


def changed(want, got, field):
    """Where two lists of rows or entries differ first"""
    return next((f"{field} {i}" for i, (a, b) in enumerate(zip(want, got)) if a != b), None)


def to_entry_0(which):
    """A fault that goes to the first control block of its call: seen by the joint call where that is another entry's"""
    return lambda s, entries, e: [changed(s.controls(entries, e), s.controls(entries, e, **{which: lambda m: 0}), "ctl"), None]


def picks_reversed(s, entries, e):
    picks = [s.pick(chosen, logits) for _, chosen, logits, _ in s.solve()[:entries * e]]
    own = [pick for i in range(entries) for pick in picks[i * e:(i + 1) * e][::-1]]
    return [changed(picks, picks[::-1], "picks"), changed(picks, own, "picks")]


def first_row_rescored(s, entries, e):
    return ["logits 1" if entries * e > 1 else None, "logits 1" if e > 1 else None]


FIRST_ROW = (RESCORE, "    x = row_at(p.x, p.x_stride, m);", "    x = p.x;", first_row_rescored)
# {screen: {broken copy: (file, text, instead, its first wrong places of the joint call and of the calls entry by entry)}}
BROKEN = {
    "head": {
        "strides of entries and rows swapped": (
            K13, "(row_at(p.x, p.x_stride, m) + c0)", "(row_at(p.x, p.x_stride, m % (p.rows / p.entries) * p.entries + m / (p.rows / p.entries)) + c0)",
            lambda s, entries, e: ["approx 1" if entries > 1 and e > 1 else None, None]),
        "a NaN is the fault of entry 0": (K13, "cp.entry_rows = entry_rows;", "cp.entry_rows = rows;", to_entry_0("approx_fault")),
        "an exact logit is the fault of entry 0": (RESCORE, "row_at(p.fault, p.fault_stride, entry)", "p.fault", to_entry_0("logit_fault")),
        "exact logits of the first row": FIRST_ROW,
    },
    "draft": {
        "every launch screens the first rows": (L1, "q.x = row_at(sp.x, sp.x_stride, r);", "q.x = sp.x;",
                                                lambda s, entries, e: ["approx 4" if entries * e > 4 else None, None]),
        "every fault is that of entry 0": (
            L1, "pp.entry_rows = entry_rows;", "pp.entry_rows = rows;",
            lambda s, entries, e: [changed(s.controls(entries, e), s.controls(entries, e, lambda m: 0, lambda m: 0), "ctl"), None]),
        "picks in reverse": (L1, "row_at(p.out, p.out_stride, m);\n  SpkStepCtl* ctl = p.ctl ?",
                             "row_at(p.out, p.out_stride, gridDim.x - 1u - m);\n  SpkStepCtl* ctl = p.ctl ?", picks_reversed),
        "exact logits of the first row": FIRST_ROW,
    },
}
CHEVRONS = {L1: [e for e in l1.CHEVRONS if e[0] == L1], K13: [], RESCORE: [e for e in l1.CHEVRONS if e[0] == RESCORE]}


def screens():
    """The shapes (entries, rows of each) and the smaller head of the two tests in tests/batch.rs"""
    head = [(2, 3), (3, 3), (4, 3), (5, 3), (8, 3), (5, 1), (8, 1), (8, 2), (9, 2), (16, 2), (1, 3), (1, 5), (1, 8), (4, 5), (3, 7), (3, 8)]
    draft = [(2, 1), (4, 1), (5, 1), (8, 1), (9, 1), (16, 1), (4, 2), (1, 3)]
    return [Screen("head", K13, 21, 1040, 1088, head, 24.0, 16, 6, BAD["head"]), Screen("draft", L1, 22, 512, 4096, draft, 96.0, 0, 3, BAD["draft"])]


BAD = {"head": (307, 5), "draft": (466, 5)}  # head row and group with a scale that is no number
FROZEN_DIGEST = "a62a4153b592cd699185fca4080d4f1713c483741fefda3c2347a536d6ea7657"  # of facts() of both, fixed before the first build


def facts(screen):
    """What is frozen of a screen: digests, the candidates of every row, the rows with an exact logit that is no number, predictions"""
    answers = screen.solve()
    return {
        "inputs": hashlib.sha256(screen.inputs()).hexdigest(),
        "0xee": screen.digest(0xEE),
        "0x11": screen.digest(0x11),
        "candidates": [len(chosen) for _, chosen, _, _ in answers],
        "more than the cap": [m for m, answer in enumerate(answers) if answer[3]],
        "no number": [m for m, (_, _, logits, _) in enumerate(answers) if any(a != a for a in logits)],
        "predictions": {name: {"{}x{}".format(*shape): change[3](screen, *shape) for shape in screen.shapes} for name, change in BROKEN[screen.name].items()},
    }


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Bench(l1.Bench):
    def program(self, screen, name="", change=None):
        """The driver with copies of the two files that launch, changed as asked"""
        folder = self.folder / f"{screen.name} {name}".strip().replace(" ", "_")
        folder.mkdir()
        for file in (screen.source, RESCORE):
            text = (self.cuda / "kernels" / file).read_text()
            for _, old, new in CHEVRONS[file] + ([change[:3]] if change and change[0] == file else []):
                if text.count(old) != 1:
                    sys.exit(f"INVALID_CASE: '{old}' is in {file} {text.count(old)} times")
                text = text.replace(old, new)
            if ">>>(" in text:
                sys.exit(f"INVALID_CASE: another launch in {file}")
            (folder / file).write_text(text)
        subprocess.run([*self.compiler, f"-D{screen.name.upper()}", f'-DSCREEN_SOURCE="{folder / screen.source}"',
                        f'-DHEAD_SOURCE="{self.cuda / "kernels/k13_head.cu"}"', HERE / "screens.cpp", *self.common, "-o", folder / "program"], check=True)
        return folder / "program"

    def places(self, screen, program, given, fill, seed, order):
        with tempfile.TemporaryDirectory(dir=self.folder) as d:
            ran = subprocess.run([program, given, Path(d) / "out", str(seed), str(fill)], capture_output=True, text=True, timeout=900,
                                 env={**os.environ, "SPARKPLUG_EMU_BLOCK_ORDER": order})
            if ran.returncode or ran.stderr:
                return f"exit {ran.returncode}: {ran.stderr.strip()}"
            return screen.places(fill, (Path(d) / "out").read_bytes())


def main():
    if len(sys.argv) < 2 or sys.argv[2:] not in ([], ["--freeze"]):
        sys.exit(__doc__)
    sparkplug, wrong = Path(sys.argv[1]).resolve(), 0
    for name, pin in SOURCES.items():
        if hashlib.sha256((sparkplug / l1.CUDA / name).read_bytes()).hexdigest() != pin:
            sys.exit(f"INVALID_CASE: {name} is not the pinned one")
    both = screens()
    found = {screen.name: facts(screen) for screen in both}
    if sys.argv[2:]:
        print(json.dumps({"digest": digest(found), **found}))
        return 0
    if digest(found) != FROZEN_DIGEST:
        sys.exit(f"INVALID_CASE: inputs, expected bytes or predictions have digest {digest(found)}, not the frozen one")

    def report(right, text):
        nonlocal wrong
        wrong += not right
        print(f"{'as predicted' if right else 'CHANGED'}: {text}", flush=True)

    for screen in both:  # as tests/batch.rs asserts, and not all of one kind
        n, bad = found[screen.name]["candidates"], found[screen.name]["no number"]
        nonzero = sum(a != 0 for _, _, logits, _ in screen.solve() for a in logits)
        report(n[0] >= 16 and max(n) <= CAP and n[NAN_ROW] == 0 and 0 < len(bad) < len(n) - 1 and nonzero > 1000,
               f"{screen.name}: candidates {n}, {nonzero} exact logits that are not zero, no number among those of rows {bad}")

    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(5) as pool:
        bench = Bench(Path(d), sparkplug)
        for screen in both:
            (Path(d) / f"{screen.name}.inputs").write_bytes(screen.inputs())
        jobs = [(screen, name, pool.submit(bench.program, screen, name, change)) for screen in both for name, change in {"": None, **BROKEN[screen.name]}.items()]
        checks = []
        for screen, name, program in jobs:
            for run in RUNS[:1] if name else RUNS:
                checks.append((screen, name, run, pool.submit(bench.places, screen, program.result(), Path(d) / f"{screen.name}.inputs", *run)))
        for screen, name, (fill, seed, order), check in checks:
            got = check.result()
            want = {shape: found[screen.name]["predictions"][name]["{}x{}".format(*shape)] if name else [None, None] for shape in screen.shapes}
            if not name:
                report(got == want, f"{screen.name}, fill {fill:#x}, seed {seed}, {order}: " + (f"{len(want)} shapes, in one call and entry by entry, equal" if got == want else str(got)))
                continue
            seen = "; ".join(f"{entries}x{e} {joint or 'equal'} | {alone or 'equal'}" for (entries, e), (joint, alone) in got.items()) if isinstance(got, dict) else got
            report(got == want and any(joint for joint, _ in want.values()), f"{screen.name}, broken copy '{name}', first wrong in one call | entry by entry: {seen}")
    print("BATCH SCREENS CHANGED" if wrong else "BATCH SCREENS MATCH. Synthetic CPU cases only. No device parity and no production coverage.")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
