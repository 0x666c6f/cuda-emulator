#!/usr/bin/env python3
"""Run Sparkplug's draft head screen (L1) from its launcher to its pick on the CPU emulator.

  check.py SPARKPLUG_ROOT [--falsify | --gate]

Without an option: every case, twice filled, with three seeds, against bytes computed here from the definition, and
the routes that have to be refused. --falsify also builds broken copies and checks that each is wrong where predicted.
--gate compiles the route without one missing name at a time and exits 4 while each is needed exactly where README.md
says, 1 when anything else is wrong. README.md says what this does and does not show.
"""
import hashlib
import random
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from frozen_byte_compare import MATCH, compare  # noqa: E402

CUDA = "crates/sparkplug-cuda/"
SOURCES = {
    "kernels/l1_draft_screen.cu": "971afb018c5bc2c5c02a2b7d47e072c4a074c33b17f4ea9d3e6f2dcbd7f2e474",
    "kernels/head_rescore.cuh": "c7734fb571a7f860e1984fc52021c4c5bd82007042eb685a48cb142ed877dd95",
    "kernels/sampler_math.cuh": "144ed3605bd75fb1e99de516cb85954bc2f3ba12cf54cd0f3eeb9dd406d32ade",
    "kernels/argmax.cuh": "6fdefda999b1ac64b70ebae0cbb8457a08d4297c299762ca6e1f5eeb02125bfa",
    "kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    "kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    "include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    "include/sparkplug_m2.h": "8c915a54c484ee54d3d300a554426ccceb38d25b698c5c1a05e677eaa18e1f37",
    "shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
}
L1, RESCORE = "l1_draft_screen.cu", "head_rescore.cuh"
# g++ has no <<<...>>>: every launch of both files, as spk_launch in a copy. Nothing else of the consumer changes.
CHEVRONS = [
    (L1, "k_q2_screen<R><<<blocks, threads, smem, spk_stream(rt)>>>(p);", "spk_launch(rt, k_q2_screen<R>, blocks, threads, smem, p);"),
    (L1, "k_q2_select<<<rows, kSelectThreads, 0, spk_stream(rt)>>>(se);", "spk_launch(rt, k_q2_select, rows, kSelectThreads, 0, se);"),
    (L1, "k_pick_draw<<<rows, kPickThreads, 0, spk_stream(rt)>>>(pp);", "spk_launch(rt, k_pick_draw, rows, kPickThreads, 0, pp);"),
    (L1, "k_pick<<<rows, kPickThreads, 0, spk_stream(rt)>>>(pp);", "spk_launch(rt, k_pick, rows, kPickThreads, 0, pp);"),
    (RESCORE, "k_rescore_u4<<<grid, 32u * (rp.ks > 4u ? rp.ks : 4u), 0, spk_stream(rt)>>>(rp);",
     "spk_launch(rt, k_rescore_u4, grid, 32u * (rp.ks > 4u ? rp.ks : 4u), 0, rp);"),
    (RESCORE, "k_rescore_mma<<<grid, 32u * (ks > 4u ? ks : 4u), 0, spk_stream(rt)>>>(rp);",
     "spk_launch(rt, k_rescore_mma, grid, 32u * (ks > 4u ? ks : 4u), 0, rp);"),
]
# What the core lacks: {-DL1_WITHOUT_...: (the names the compiler misses, {file: lines that need them})}. g++ reports an
# undeclared function once in each function that calls it.
MISSING = {
    "short2": ({"short2", "make_short2"}, {RESCORE: {78, 100, 130}}),
    "noinline": ({"__noinline__"}, {"sampler_math.cuh": {14}}),
    "shfl_down_sync": ({"__shfl_down_sync"}, {L1: {355, 372}}),
    "syncthreads_or": ({"__syncthreads_or"}, {L1: {357, 374, 448}}),
    "dsub_rn": ({"__dsub_rn"}, {"sampler_math.cuh": {22}}),
}
FLAGS = ["-std=c++17", "-O2", "-Wall", "-Wno-unknown-pragmas", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init",
         "-ffp-contract=off", "-fmax-errors=0", "-fdiagnostics-color=never"]
FROZEN = {
    "inputs": "40a2b45464858f7570dc34a1f1352fd3033c46538245742778873adada904595",
    0xEE: "11dd2fe2a8214855d478a77672c8bc7fcefa974d65dcaaa2681c8bae6e4321db",
    0x11: "1835efc887efade38627d672b7ac9f1cfbaa54c492c6a4b26084c35293b280c0",
}
FILLS, SEEDS, GUARD = (0xEE, 0x11), (1, 2, 3), 512
NAN, NO_DRAFT = float("nan"), 0xFFFFFFFF
NUMERIC_FAULT, CONFIDENCE = 4, 2  # SpkStepCtl flags_out, flags_in
BLOCKS, ROWS = 64, 2


class Case:
    """One call of two entries with a row each. Q2 weights are 0 to 3, INT4 weights -8 to 7 at scale 1, activations
    small integers: every sum is an integer far below 2^24, exact in FP32 in any order."""

    def __init__(self, seed, cap, margin, d=512, same=(), nan_row=None, draft_index=0, draw=0, flags_in=0):
        rng = random.Random(seed)
        self.v, self.d, self.cap, self.margin, self.draft_index, self.draw, self.flags_in = 32, d, cap, margin, draft_index, draw, flags_in
        self.q2 = [[rng.getrandbits(2) for _ in range(d)] for _ in range(self.v)]
        self.int4 = [[rng.getrandbits(4) for _ in range(d)] for _ in range(self.v)]
        for row in same[1:]:  # rows that tie with same[0], on the screen and after it
            self.q2[row], self.int4[row] = self.q2[same[0]], self.int4[same[0]]
        self.x = [[rng.getrandbits(2) - 1 for _ in range(d)] for _ in range(ROWS)]
        if same:  # and are the best of row 0
            self.x[0] = [q - 1 for q in self.q2[same[0]]]
        if nan_row is not None:
            self.x[nan_row][d - 1] = NAN
        self.shortlist = [7 * i + 1000 for i in range(self.v)]

    def inputs(self):
        """Packed by the layouts' definition (sparkplug-core/src/layouts.rs)"""
        v, d = self.v, self.d
        head, codes = b"", [0] * (v * d // 16)
        for tile in range(v // 16):
            nibbles = [0] * (2 * d)
            for r in range(16):
                for c in range(d):
                    word = c // 16 * 32 + 4 * (r % 8) + c % 8 // 2
                    nibbles[word] |= self.int4[16 * tile + r][c] << 4 * (c % 2 + 2 * (r // 8) + 4 * (c % 16 // 8))
                    word = tile * d + c // 64 * 64 + c % 64 // 32 * 32 + 4 * (r % 8) + c % 8 // 2
                    codes[word] |= self.q2[16 * tile + r][c] << 2 * (c % 2 + 2 * (r // 8) + 4 * (c % 16 // 8)) + 16 * (c % 32 // 16)
            part = struct.pack(f"<{2 * d}I", *nibbles) + struct.pack("<H", 0x3F80) * (d // 2) + b"\x88" * (d // 4)  # scale 1, zero 8
            head += part.ljust(-(-len(part) // 128) * 128, b"\0")
        params = struct.pack("<I", 0x3C00) * (v * d // 64)  # FP16: step 1, offset 0
        x = b"".join(struct.pack("<f", value)[2:] for row in self.x for value in row)
        return (struct.pack("<3If3I", v, d, self.cap, self.margin, self.draft_index, self.draw, self.flags_in)
                + head + struct.pack(f"<{len(codes)}I", *codes) + params + x + struct.pack(f"<{v}I", *self.shortlist))

    def solve(self, m):
        """(approximate logits, candidates, their exact logits) of row m: reference l1_draft_screen.rs"""
        x = self.x[m]
        approx = [sum(q * a for q, a in zip(row, x)) for row in self.q2]
        if any(a != a for a in approx):
            return approx, [], []
        for level in range(6):
            least = max(approx) - (self.margin / 2 ** level if level < 5 else 0)
            chosen = [i for i, a in enumerate(approx) if a >= least]
            if len(chosen) <= self.cap:
                break
        chosen = chosen[:self.cap]
        return approx, chosen, [sum((w - 8) * a for w, a in zip(self.int4[i], x)) for i in chosen]

    def expected(self, fill):
        """{field: bytes}"""
        blank = bytes([fill])
        launches = [("S", BLOCKS, 1, 32, 8 * self.d), ("C", ROWS, 1, 1024, 0), ("U", min(self.cap, 128), ROWS, 128, 0), ("P", ROWS, 1, 128, 0)]
        log = struct.pack("<I", 4) + b"".join(struct.pack("<5I", ord(k), *rest) for k, *rest in launches)
        approx = b""
        ids, exact = (bytearray(blank * (4 * ROWS * self.cap)) for _ in range(2))
        picks, control = bytearray(blank * (4 * ROWS)), bytearray(blank * (512 * ROWS))
        for m in range(ROWS):
            logits, chosen, values = self.solve(m)
            # The first of the block maxima makes way for the count. A block's tiles: t0 = b T / 64 up to (b + 1) T / 64.
            tiles = self.v // 16
            spans = [(b * tiles // BLOCKS * 16, (b + 1) * tiles // BLOCKS * 16) for b in range(1, BLOCKS)]
            maxima = [max([float("-inf")] + [a for a in logits[lo:hi] if a == a]) for lo, hi in spans]
            approx += b"".join(b"\0\0\xc0\x7f" if a != a else struct.pack("<f", a) for a in logits)
            approx += struct.pack("<I63f", len(chosen), *maxima)
            at = 4 * m * self.cap
            listed = (chosen + [NO_DRAFT])[:self.cap]
            ids[at:at + 4 * len(listed)] = struct.pack(f"<{len(listed)}I", *listed)
            exact[at:at + 4 * len(values)] = struct.pack(f"<{len(values)}f", *values)
            best = max(range(len(chosen)), key=lambda i: (values[i], -chosen[i]), default=None)
            pick = struct.pack("<I", NO_DRAFT if best is None else self.shortlist[chosen[best]])
            control[512 * m + 188:512 * m + 192] = struct.pack("<I", self.flags_in)
            control[512 * m + 240:512 * m + 248] = bytes(8)
            control[512 * m + 332:512 * m + 336] = struct.pack("<I", 0x100 | (0 if chosen else NUMERIC_FAULT))
            if self.draft_index:
                place = 512 * m + 24 + 4 * self.draft_index
                control[place:place + 4] = pick
            else:
                picks[4 * m:4 * m + 4] = pick
        guard = blank * GUARD
        fields = {"approx": approx, "ids": ids, "logits": exact, "argmax": picks, "ctl": control}
        return {"status": bytes(4), "launches": log, **{name: guard + bytes(data) + guard for name, data in fields.items()}}


CASES = {
    "all candidates of the margin fit": Case(1, 32, 24.0),
    "the margin halves": Case(2, 3, 96.0),
    "more ties than the cap": Case(3, 2, 8.0, same=(5, 17, 21, 30)),
    "a row without a number": Case(4, 8, 16.0, nan_row=1),
    "a draft without confidence": Case(5, 8, 16.0, draft_index=3),
}
REFUSED = {
    "a draft with confidence": (Case(5, 8, 16.0, draft_index=3, flags_in=CONFIDENCE), "__shfl_down_sync"),
    "a sampled draft": (Case(5, 8, 16.0, draft_index=3, draw=1), "__syncthreads_or"),
    "a head off the 4-bit integer path": (Case(6, 8, 16.0, d=64), "k_rescore_mma"),
}
# {broken copy: (file, text, instead, {case: field of its first wrong byte})}. One for each kernel of the route.
BROKEN = {
    "screen reads the wrong slot": (L1, "8u * ((c >> 3) & 1u)", "0u * ((c >> 3) & 1u)", {name: "approx" for name in CASES}),
    "margin never shrinks": (L1, "if (t <= p.cap || j + 1u == kLevels) {", "if (t <= p.cap || true) {", {"the margin halves": "approx"}),
    "zero point dropped": (RESCORE, "& 15u) - zp;", "& 15u) - 0 * zp;", {name: "logits" for name in CASES}),
    "shortlist not applied": (L1, "if (tid == 0) *out = p.shortlist ? p.shortlist[best.id] : best.id;", "if (tid == 0) *out = best.id;",
                              {name: "ctl" if case.draft_index else "argmax" for name, case in CASES.items()}),
}


class Bench:
    def __init__(self, folder, sparkplug):
        self.folder, self.cuda = folder, sparkplug / CUDA
        ours, theirs = (ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include"), (self.cuda / x for x in ("kernels", "shim", "include"))
        self.compiler = ["g++", *FLAGS, *(f"-I{x}" for x in ours), *(f"-isystem{x}" for x in theirs)]
        self.common = []
        for file in ("emu/cuda_emu.cpp", "emu/api.cpp", "adapters/sparkplug/runtime.cpp"):
            self.common.append(folder / f"{Path(file).stem}.o")
            subprocess.run([*self.compiler, "-c", ROOT / file, "-o", self.common[-1]], check=True)

    def copy(self, name, change=None):
        """-DL1_SOURCE for a folder of its own with both files that launch, changed as asked."""
        copy = self.folder / f"{name}.source"
        copy.mkdir()
        for file in (L1, RESCORE):
            text = (self.cuda / "kernels" / file).read_text()
            for _, old, new in [e for e in CHEVRONS + ([change] if change else []) if e[0] == file]:
                if text.count(old) != 1:
                    sys.exit(f"INVALID_CASE: '{old}' is in {file} {text.count(old)} times")
                text = text.replace(old, new)
            if ">>>(" in text:
                sys.exit(f"INVALID_CASE: another launch in {file}")
            (copy / file).write_text(text)
        return f'-DL1_SOURCE="{copy / L1}"'

    def program(self, name, change=None):
        # No unresolved symbol: the launcher needs no other launcher.
        subprocess.run([*self.compiler, self.copy(name, change), HERE / "route.cpp", *self.common, "-o", self.folder / name], check=True)
        return self.folder / name

    def run(self, program, inputs, fill, seed):
        given, out = self.folder / "inputs", self.folder / "out"
        given.write_bytes(inputs)
        out.unlink(missing_ok=True)
        ran = subprocess.run([program, given, out, str(seed), str(fill)], capture_output=True, text=True, timeout=300)
        return ran, out.read_bytes() if out.exists() else b""


def first_wrong(want, got):
    """The field of the first byte that differs, or None"""
    at = 0
    for field, data in want.items():
        if got[at:at + len(data)] != data:
            return field
        at += len(data)
    return None if at == len(got) else "(size)"


def gate(bench):
    source, wrong = bench.copy("gate"), 0
    for define, (names, places) in {"": (set(), {}), **MISSING}.items():
        ran = subprocess.run([*bench.compiler, source, *([f"-DL1_WITHOUT_{define}"] if define else []), "-fsyntax-only", HERE / "route.cpp"],
                             capture_output=True, text=True)
        lines, said = {}, set()
        for file, line, text in re.findall(r"^(\S+?):(\d+):\d+: error: (.*)$", ran.stderr, re.M):
            missed = set(re.findall(r"[‘'](\w+)[’'] (?:was not declared|does not name a type)", text)) & names
            if missed:
                said |= missed
                lines.setdefault(Path(file).name, set()).add(int(line))
        right = said == names and lines == places and bool(ran.returncode) == bool(define)
        wrong += not right
        print(f"{'as predicted' if right else 'CHANGED'}: without {', '.join(sorted(names)) or 'nothing'}: exit {ran.returncode}, "
              + (", ".join(f"{f}:{sorted(n)}" for f, n in sorted(lines.items())) or "no error"))
        if not right:
            print(ran.stderr)
    core = "".join((ROOT / "emu" / f).read_text() for f in ("cuda_builtins.h", "cuda_emu.h", "include/cuda_runtime.h"))
    supplied = sorted(n for names, _ in MISSING.values() for n in names if re.search(rf"\b{n}\b", core))
    print(f"named by the core: {', '.join(supplied) or 'none of them'}")
    if wrong:
        print("L1 GATE CHANGED")
        return 1
    print("L1 GATE OPEN: the route needs these names and no other")
    return 4


def main():
    if len(sys.argv) < 2 or sys.argv[2:] not in ([], ["--falsify"], ["--gate"]):
        sys.exit(__doc__)
    sparkplug, mode = Path(sys.argv[1]).resolve(), sys.argv[2:]
    for name, digest in SOURCES.items():
        if hashlib.sha256((sparkplug / CUDA / name).read_bytes()).hexdigest() != digest:
            sys.exit(f"INVALID_CASE: {name} is not the pinned one")
    with tempfile.TemporaryDirectory() as d:
        bench = Bench(Path(d), sparkplug)
        if mode == ["--gate"]:
            return gate(bench)
        inputs = {name: case.inputs() for name, case in CASES.items()}
        want = {(name, fill): case.expected(fill) for name, case in CASES.items() for fill in FILLS}
        for key, digest in FROZEN.items():
            data = b"".join(inputs.values()) if key == "inputs" else b"".join(b"".join(want[name, key].values()) for name in CASES)
            if hashlib.sha256(data).hexdigest() != digest:
                sys.exit(f"INVALID_CASE: {key if key == 'inputs' else hex(key)} has digest {hashlib.sha256(data).hexdigest()}, not the frozen one")

        program, wrong = bench.program("route"), 0
        for fill in FILLS:
            outs = []
            for seed in SEEDS:
                ran, got = bench.run(program, b"".join(inputs.values()), fill, seed)
                if ran.returncode:
                    sys.exit(f"exit {ran.returncode}: {ran.stderr}")
                outs.append(got)
            whole = b"".join(b"".join(want[name, fill].values()) for name in CASES)
            for other in outs[1:]:
                status, report = compare(whole, FROZEN[fill], outs[0], other)
                wrong += status != MATCH
                if status != MATCH:
                    print("\n".join(report))
        print(f"L1 launcher to pick, {len(CASES)} cases, {len(FILLS)} fills, {len(SEEDS)} seeds: {'MISMATCH' if wrong else 'MATCH'}")
        for name, (case, what) in REFUSED.items():
            ran, got = bench.run(program, case.inputs(), FILLS[0], SEEDS[0])
            right = ran.returncode == -6 and f"REFUSED: {what} (" in ran.stderr and not got
            wrong += not right
            print(f"{'refused' if right else 'NOT REFUSED'}: {name}: exit {ran.returncode}, {ran.stderr.strip()}")
        for name, (file, old, new, places) in (BROKEN if mode else {}).items():
            broken, found = bench.program(name.replace(" ", "_"), (file, old, new)), {}
            for case in CASES:
                ran, got = bench.run(broken, inputs[case], FILLS[0], SEEDS[0])
                field = f"exit {ran.returncode}" if ran.returncode else first_wrong(want[case, FILLS[0]], got)
                if field:
                    found[case] = field
            right = found == places
            wrong += not right
            print(f"{'caught' if right else 'NOT AS PREDICTED'}: {name}: {found}")
        return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
