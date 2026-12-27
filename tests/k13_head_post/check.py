#!/usr/bin/env python3
"""Run Sparkplug's K13 launcher and its k_head_post kernel on the CPU emulator.

  check.py SPARKPLUG_ROOT [--falsify | --link-gate] [compiler argument ...]

Without an option: every case, twice filled, with three seeds, against bytes computed here from the definition.
--falsify also builds broken copies and checks that each is wrong exactly where predicted.
--link-gate builds without the stubs for the other kernels' launchers: exit 4 while some of them are missing, 1
when anything else is wrong, 0 when K13 links. Other arguments go to the compiler; the gate takes objects.
All three exit 4, and run nothing, on a core that has no atomicOr: K13 brings no replacement.
README.md says what this does and does not show.
"""
import hashlib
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
    CUDA + "kernels/argmax.cuh": "6fdefda999b1ac64b70ebae0cbb8457a08d4297c299762ca6e1f5eeb02125bfa",
    CUDA + "kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    CUDA + "kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    CUDA + "include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    CUDA + "include/sparkplug_m2.h": "8c915a54c484ee54d3d300a554426ccceb38d25b698c5c1a05e677eaa18e1f37",
    CUDA + "shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
}
FROZEN = {
    "inputs": "6740004fc7a39dbc6467213e72e729b8c9ff95acfc0ee9d38594c32376305e82",
    0xEE: "6441e9a6a09a1df2c58dd7ef2baa97b33b279db2693a57d39a8ad43fd946db7a",
    0x11: "55b030a83f7e07cea50efab5bd5eed56d868c88c4b7ce5777d63a161be6741a0",
}
FILLS, SEEDS, GUARD = (0xEE, 0x11), (1, 2, 3), 128  # GUARD: words on each side of a buffer
SCREEN, RESCORE, FULL, ARGMAX = 1, 2, 4, 8  # SpkHeadArgs.ops
ALL, COMMIT = 0, 1  # row_sel
UNSUPPORTED, INVALID, FAULTED = 2, 4, 6  # SpkStatus
NUMERIC_FAULT = 4  # flags_out
CTL, SHORTLIST, OUTPUT, LOGITS, ARGS, RT = 1, 2, 4, 8, 16, 32  # which pointers are not null
USUAL = CTL | LOGITS | ARGS | RT
NAN, INF = float("nan"), float("inf")


class Case:
    """One call. `edits` {(row, id): logit} go over a finite background; `events` is the order of the launches."""

    def __init__(self, events="LP", vocab=2500, rows=1, row_sel=ALL, ops=FULL | ARGMAX, reserved=0, sms=20, stride=0, commit=0,
                 flags=0, has=USUAL | OUTPUT, linear=0, screen=0, draft=0, picks=None, edits=None, flat=None, status=0, error="",
                 blocks=1):
        self.events, self.vocab, self.rows, self.row_sel, self.ops, self.reserved = events, vocab, rows, row_sel, ops, reserved
        self.sms, self.stride, self.commit, self.flags, self.has, self.linear = sms, stride, commit, flags, has, linear
        self.screen, self.draft, self.status, self.error, self.blocks = screen, draft, status, error, blocks
        self.picks = rows if picks is None else picks
        # Below 65,536 ids no two logits of a row are equal; all are between -128 and 128, exact in FP32.
        self.logits = [array("f", [flat] * vocab if flat is not None else
                             (((40503 * i + 911 * r + 77) % 65536 - 32768) / 256 for i in range(vocab))) for r in range(rows)]
        for (r, i), value in (edits or {}).items():
            self.logits[r][i] = value
        self.shortlist = array("I", (100000 + 7 * i for i in range(vocab))) if has & SHORTLIST else array("I")

    def inputs(self):
        head = struct.pack("<15I", self.vocab, self.rows, self.rows, self.row_sel, self.ops, self.reserved, self.sms, self.stride,
                           self.commit, self.flags, self.has, self.linear, self.screen, self.draft, self.picks)
        return head + b"".join(row.tobytes() for row in self.logits) + self.shortlist.tobytes()

    def expected(self, fill):
        """{field: bytes} from the definition (sparkplug-core's reference/k13.rs) and the launcher's text."""
        blank = bytes([fill])
        selected = [self.commit] if self.row_sel == COMMIT else list(range(self.rows))
        computed = "L" in self.events and not self.linear
        rows = [row.tobytes() if (r in selected and computed) or (self.row_sel == COMMIT and r != self.commit)
                else blank * (4 * self.vocab) for r, row in enumerate(self.logits)]
        picks, flags = bytearray(blank * (4 * self.picks)), self.flags
        if "P" in self.events:
            if self.has & CTL and any(v != v or v in (INF, -INF) for r in selected for v in self.logits[r]):
                flags |= NUMERIC_FAULT
            if self.ops & ARGMAX:
                for r in selected:
                    best = pick(self.logits[r])
                    at = r * (self.stride or 4)
                    picks[at:at + 4] = struct.pack("<I", self.shortlist[best] if self.shortlist else best)
        control = bytearray(blank * 512)
        control[328:336] = struct.pack("<2I", self.commit, flags)
        mapped = (1, 1, 1, 1, 1, 1, 0, 0, 0, 4, self.rows, self.row_sel, 0, 0, 1, 1, 0) if "L" in self.events else (0,) * 17
        edge = blank * (4 * GUARD)
        return {
            "status": struct.pack("<I", self.status),
            "error": self.error.encode().ljust(64, b"\0"),
            "events": self.events.encode().ljust(8, b"\0"),
            "linear": struct.pack("<17I", *mapped),
            "grid": struct.pack("<3I", *((self.blocks, 1024, 0) if "P" in self.events else (0, 0, 0))),
            "logits": b"\xff" * (4 * GUARD) + b"".join(rows) + b"\xff" * (4 * GUARD),
            "argmax": edge + bytes(picks) + edge,
            "ctl": edge + bytes(control) + edge,
        }


def pick(row):
    """The first of the largest; no NaN is larger than anything, and nothing is larger than a NaN in front."""
    best = 0
    for i, v in enumerate(row):
        if v > row[best]:
            best = i
    return best


BESTS = {(0, 10): 500, (1, 2000): 500, (2, 1234): 500}
SMALL = dict(events="", vocab=64)
CASES = {
    # The pick, in one block.
    "ties": Case(edits={(0, 900): 500, (0, 1025): 500, (0, 2049): 500}),
    "zeros of both signs tie": Case(flat=-1.0, edits={(0, 7): -0.0, (0, 40): 0.0, (0, 1040): 0.0}),
    "NaN first": Case(edits={(0, 0): NAN, (0, 5): 900}),
    "NaN inside": Case(edits={(0, 3): NAN, (0, 1200): NAN, (0, 77): 900}),
    "all -inf": Case(flat=-INF),
    "all NaN": Case(flat=NAN),
    "+inf": Case(edits={(0, 1999): INF}, flags=2),
    "shortlist": Case(edits={(0, 2499): 500}, has=USUAL | OUTPUT | SHORTLIST, flags=0x103),
    "stride 0": Case(rows=3, edits=BESTS, picks=4),
    "stride 16": Case(rows=3, edits=BESTS, stride=16, picks=12),
    "commit, argmax": Case(rows=4, row_sel=COMMIT, commit=2, stride=16, picks=16,
                           edits={(0, 1): INF, (1, 0): INF, (3, 0): INF, (2, 1717): 500}),
    "argmax without ctl": Case(rows=2, has=LOGITS | ARGS | RT | OUTPUT, edits={(0, 2100): 500, (1, 2200): 500, (1, 5): NAN}),
    # Finiteness alone, in many blocks.
    "commit, fault": Case(rows=4, row_sel=COMMIT, commit=3, ops=FULL, blocks=20, edits={(3, 2400): NAN}),
    "commit, others not finite": Case(rows=4, row_sel=COMMIT, commit=1, ops=FULL, blocks=20, flags=1,
                                      edits={(0, 0): NAN, (2, 0): NAN, (3, 0): NAN}),
    "clean, outputs not asked for": Case(rows=2, vocab=12345, sms=5, ops=FULL, blocks=5, flags=0x103,
                                         has=USUAL | OUTPUT | SHORTLIST, edits={(0, 4321): 500}),
    "last logit": Case(vocab=12345, sms=5, ops=FULL, blocks=5, flags=3, edits={(0, 12344): NAN}),
    "last block, middle row": Case(rows=3, vocab=12345, sms=5, ops=FULL, blocks=5, edits={(1, 5119): -INF}),
    "64 blocks": Case(rows=2, vocab=131073, sms=100, ops=FULL, blocks=64),
    "32 blocks for a commit row": Case(rows=2, vocab=131073, sms=100, ops=FULL, blocks=32, row_sel=COMMIT, commit=1, flags=2,
                                       edits={(0, 9): INF}),
    "neither ctl nor argmax": Case("L", ops=FULL, has=LOGITS | ARGS | RT, edits={(0, 9): NAN}),
    # Routes.
    "audit": Case("LPQ", ops=FULL | ARGMAX | SCREEN),
    "audit, screen refuses": Case("LPQ", ops=FULL | ARGMAX | RESCORE, screen=UNSUPPORTED, status=UNSUPPORTED, error="STUB screen"),
    "full head with the draft tag": Case(ops=FULL, reserved=1, blocks=20),
    "screen": Case(**{**SMALL, "events": "Q"}, ops=SCREEN),
    "rescore refuses": Case(**{**SMALL, "events": "Q"}, ops=RESCORE, screen=FAULTED, status=FAULTED, error="STUB screen"),
    "draft screen": Case(**{**SMALL, "events": "D"}, ops=SCREEN | FULL, reserved=1),
    "draft rescore refuses": Case(**{**SMALL, "events": "D"}, ops=RESCORE, reserved=1, draft=UNSUPPORTED, status=UNSUPPORTED,
                                  error="STUB draft"),
    "no operation": Case(**SMALL, ops=0),
    "argmax without the full head": Case(**SMALL, ops=ARGMAX),
    # Refusals.
    "linear refuses": Case(**{**SMALL, "events": "L"}, linear=UNSUPPORTED, status=UNSUPPORTED, error="STUB linear"),
    "no logits": Case(**SMALL, has=CTL | ARGS | RT | OUTPUT, status=UNSUPPORTED, error="K13: the full head needs a logits buffer"),
    "no argmax output": Case(**SMALL, has=USUAL, status=INVALID, error="K13: ARGMAX without an output"),
    "commit without ctl": Case(**SMALL, has=LOGITS | ARGS | RT | OUTPUT, row_sel=COMMIT, status=INVALID,
                               error="K13: ROWS_COMMIT needs the step control block"),
    "no arguments": Case(**SMALL, has=RT, status=INVALID, error="K13: null arguments"),
    "no runtime": Case(**SMALL, has=ARGS, status=INVALID),
}

FLAG = "ctl[83]"  # flags_out
PICKED = [name for name, c in CASES.items() if "P" in c.events and c.ops & ARGMAX]
# Each fault: file, text, replacement, and for each case it breaks the first wrong word and what it holds there.
FAULTS = {
    "higher id of a tie": ("argmax.cuh", "b.id < a.id", "b.id > a.id",
                           {"ties": ("argmax[0]", 2049), "zeros of both signs tie": ("argmax[0]", 1040)}),
    "ties as they come": ("argmax.cuh", "(b.v > a.v || (b.v == a.v && b.id < a.id))", "(b.v > a.v)",
                          {"ties": ("argmax[0]", 1025), "zeros of both signs tie": ("argmax[0]", 1040)}),
    "NaN in front passed over": ("argmax.cuh", "isnan(first.v) || ", "", {"NaN first": ("argmax[0]", 5)}),
    "shortlist not applied": ("k13_head.cu", "shortlist ? shortlist[best] : best", "best", {"shortlist": ("argmax[0]", 2499)}),
    "stride of the picks ignored": ("k13_head.cu", "row_at(argmax_out, argmax_stride, r)", "row_at(argmax_out, 4u, r)",
                                    {"stride 16": ("argmax[1]", 2000), "commit, argmax": ("argmax[2]", 1717)}),
    "stride 0 taken as it is": ("k13_head.cu", ": sizeof(uint32_t)", ": 0u",
                                {"stride 0": ("argmax[0]", 1234), "argmax without ctl": ("argmax[0]", 2200)}),
    "row 0 for the commit row": ("k13_head.cu", "row_sel == SPK_ROWS_COMMIT ? ctl->commit_row : 0u", "0u",
                                 {"commit, argmax": ("argmax[0]", 1), "commit, fault": (FLAG, 0),
                                  "commit, others not finite": (FLAG, 5), "32 blocks for a commit row": (FLAG, 6)}),
    "first row only": ("k13_head.cu", "? 1u : rows;", "? 1u : 1u;",
                       {"stride 0": ("argmax[1]", "fill"), "stride 16": ("argmax[4]", "fill"),
                        "argmax without ctl": ("argmax[1]", "fill"), "last block, middle row": (FLAG, 0)}),
    "last logit not checked": ("k13_head.cu", "i < vocab;", "i + 1u < vocab;", {"last logit": (FLAG, 3)}),
    "one logit too many": ("k13_head.cu", "i < vocab;", "i <= vocab;",
                           {"ties": (FLAG, 4), "zeros of both signs tie": (FLAG, 4), "shortlist": (FLAG, 0x107), "stride 0": (FLAG, 4),
                            "stride 16": (FLAG, 4), "commit, argmax": (FLAG, 4), "commit, others not finite": (FLAG, 5),
                            "clean, outputs not asked for": (FLAG, 0x107), "64 blocks": (FLAG, 4),
                            "32 blocks for a commit row": (FLAG, 6), "audit": (FLAG, 4), "audit, screen refuses": (FLAG, 4),
                            "full head with the draft tag": (FLAG, 4)}),
    "every block checks the first one's": ("k13_head.cu", "blockIdx.x * blockDim.x + threadIdx.x", "threadIdx.x",
                                           {"commit, fault": (FLAG, 0), "last logit": (FLAG, 3), "last block, middle row": (FLAG, 0)}),
    "infinities pass": ("k13_head.cu", "!isfinite(row[i])", "isnan(row[i])",
                        {"all -inf": (FLAG, 0), "+inf": (FLAG, 2), "last block, middle row": (FLAG, 0)}),
    "fault not raised": ("k13_head.cu", "if (bad && ctl)", "if (false && bad && ctl)",
                         {"NaN first": (FLAG, 0), "NaN inside": (FLAG, 0), "all -inf": (FLAG, 0), "all NaN": (FLAG, 0),
                          "+inf": (FLAG, 2), "commit, fault": (FLAG, 0), "last logit": (FLAG, 3), "last block, middle row": (FLAG, 0)}),
    "flags assigned": ("k13_head.cu", "atomicOr(&ctl->flags_out, (uint32_t)SPK_CTL_NUMERIC_FAULT)",
                       "ctl->flags_out = SPK_CTL_NUMERIC_FAULT", {"+inf": (FLAG, 4), "last logit": (FLAG, 4)}),
    "argmax in many blocks": ("k13_head.cu", "argmax ? 1u :", "argmax ? 32u :", {name: ("grid[0]", 20) for name in PICKED}),
    "blocks for every row of a commit": ("k13_head.cu", "(a->row_sel == SPK_ROWS_COMMIT ? 1u : a->rows) + 262143u", "a->rows + 262143u",
                                         {"32 blocks for a commit row": ("grid[0]", 64)}),
    "picks not asked for": ("k13_head.cu", "argmax ? a->argmax_out : nullptr", "a->argmax_out",
                            {name: (f"argmax[{c.commit}]", pick(c.logits[c.commit])) for name, c in CASES.items()
                             if "P" in c.events and name not in PICKED}),
    "row selection not passed on": ("k13_head.cu", "l.row_sel = a->row_sel;", "",
                                    {name: ("linear[11]", 0) for name, c in CASES.items() if c.row_sel and "L" in c.events}),
    "linear error dropped": ("k13_head.cu", 'SPK_TRY(spk_linear_launch(rt, &l, "K13", true));', 'spk_linear_launch(rt, &l, "K13", true);',
                             {"linear refuses": ("status[0]", 0)}),
    "no screen after the full head": ("k13_head.cu", "  return screen ? spk_head_q2_screen(rt, a) : SPK_OK;\n}", "  return SPK_OK;\n}",
                                      {"audit": ("events[0]", int.from_bytes(b"LP\0\0", "little")),
                                       "audit, screen refuses": ("status[0]", 0)}),
    "draft screens to the Q2 screen": ("k13_head.cu", "a->reserved == SPK_M2_HEAD_DRAFT", "false",
                                       {"draft screen": ("events[0]", int.from_bytes(b"LPQ\0", "little")),
                                        "draft rescore refuses": ("status[0]", 0)}),
    # Which picks go wrong depends on the order of the warps, so on the seed: some must, and nothing else may.
    "picks of the warps read too early": ("argmax.cuh", "red[threadIdx.x >> 5] = best;\n  __syncthreads();",
                                          "red[threadIdx.x >> 5] = best;", None),
}
# What K13 calls in other kernels' files.
MISSING = {"spk_linear_launch", "spk_head_q2_screen", "spk_m2_draft_head_screen"}

# The build flags of CMakeLists.txt, which the emulator needs.
FLAGS = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off"]


class Bench:
    def __init__(self, folder, sparkplug, extra):
        self.folder, self.cuda, self.extra = folder, sparkplug / CUDA, extra
        self.core = folder / "core.o"
        subprocess.run(["g++", *FLAGS, f"-I{ROOT / 'emu'}", f"-I{ROOT / 'emu/include'}", "-c", ROOT / "emu/cuda_emu.cpp", "-o", self.core],
                       check=True)

    def command(self, driver, source, program, *more):
        includes = [ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include", *(self.cuda / x for x in ("kernels", "shim", "include"))]
        return ["g++", *FLAGS, *more, *(f"-I{x}" for x in includes), f'-DK13_SOURCE="{source}"', driver,
                ROOT / "adapters/sparkplug/runtime.cpp", self.core, *self.extra, "-o", program]

    def run(self, name, driver, source):
        """{(fill, seed): the capture}"""
        program, out = self.folder / name, self.folder / f"{name}.out"
        subprocess.run(self.command(driver, source, program), check=True)
        captures = {}
        for fill in FILLS:
            for seed in SEEDS:
                out.unlink(missing_ok=True)
                subprocess.run([program, self.folder / "inputs", out, str(seed), str(fill)], check=True, timeout=300)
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
            word = next(i for i in range(0, len(data), 4) if got[i:i + 4] != data[i:i + 4])
            value = int.from_bytes(got[word:word + 4], "little")
            index = word // 4 - (GUARD if field in ("logits", "argmax", "ctl") else 0)
            wrong[case] = (f"{field}[{index}]", "fill" if value == fill * 0x01010101 else value)
    if at != len(capture):
        wrong["(size)"] = (len(capture), at)
    return wrong


def attempt(bench, *more):
    return subprocess.run(bench.command(HERE / "launch.cpp", bench.cuda / "kernels/k13_head.cu", bench.folder / "gate", *more),
                          capture_output=True, text=True)


def core_gate(bench):
    """0 when K13 compiles against this core, 4 when all it lacks is atomicOr, 1 for anything else."""
    compiled = attempt(bench, "-fsyntax-only")
    if not compiled.returncode:
        return 0
    if re.findall(r"\berror: (.*?)(?: in this scope|$)", compiled.stderr, re.M) in (["‘atomicOr’ was not declared"], ["'atomicOr' was not declared"]):
        print("UNRESOLVED DEPENDENCY: this core has no atomicOr (SPARKPLUG_EMU_ATOMIC_OR_U32). No K13 case ran.")
        return 4
    print("K13 DOES NOT COMPILE, and not for a missing atomicOr alone\n" + compiled.stderr)
    return 1


def link_gate(bench):
    linked = attempt(bench, "-DK13_LINK_GATE")
    unresolved = set(re.findall(r"undefined reference to [`'‘](\w+)", linked.stderr))
    print(f"without the stubs: exit {linked.returncode}, unresolved: {', '.join(sorted(unresolved)) or 'none'}")
    if not linked.returncode:
        print("LINK GATE CLOSED: K13 links without stubs")
        return 0
    if unresolved and unresolved <= MISSING and not re.search(r"\berror: (?!ld returned)", linked.stderr):
        print("LINK GATE OPEN: only launchers of other kernels are missing")
        return 4
    print("LINK GATE CHANGED: not the known reasons\n" + linked.stderr)
    return 1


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
        missing = core_gate(bench)
        if missing:
            return missing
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

        captures = bench.run("k13", HERE / "launch.cpp", bench.cuda / "kernels/k13_head.cu")
        bad = 0
        for fill in FILLS:
            for a, b in zip(SEEDS, SEEDS[1:]):
                status, report = compare(whole[fill], FROZEN[fill], captures[fill, a], captures[fill, b])
                bad += status != MATCH
                print(f"fill {fill:#x}, seeds {a} and {b}: " + "; ".join(report))
        for key, capture in captures.items():
            for case, place in wrong_words(want[key[0]], capture, key[0]).items():
                print(f"  fill {key[0]:#x}, seed {key[1]}, {case}: {place}")
        print(f"K13 launcher and k_head_post, {len(CASES)} cases: {'MISMATCH' if bad else 'MATCH'} (STUBS: the launchers K13 calls)")
        if bad or not modes:
            return 1 if bad else 0

        def fault(i, name):
            file, old, new, places = FAULTS[name]
            copy = folder / f"fault{i}"
            copy.mkdir()
            for original in (bench.cuda / "kernels/k13_head.cu", bench.cuda / "kernels/argmax.cuh", HERE / "launch.cpp"):
                text = original.read_text()
                if original.name == file:
                    if text.count(old) != 1:
                        sys.exit(f"INVALID_CASE: '{old}' is in {file} {text.count(old)} times")
                    text = text.replace(old, new)
                (copy / original.name).write_text(text)
            found = [wrong_words(want[fill], capture, fill)
                     for (fill, _), capture in bench.run(f"fault{i}.run", copy / "launch.cpp", copy / "k13_head.cu").items()]
            if places is None:
                right = all(f and all(place.startswith("argmax[") for place, _ in f.values()) for f in found)
                note = f"wrong picks alone, in {', '.join(str(len(f)) for f in found)} of {len(CASES)} cases"
            else:
                right = all(f == places for f in found)
                note = f"wrong in {len(places)} of {len(CASES)} cases, each at the predicted word and value"
            print(f"{'caught' if right else 'FALSIFIER_MISSED'}: {name}; {note if right else found}", flush=True)
            return right

        with ThreadPoolExecutor(2) as pool:
            missed = list(pool.map(fault, range(len(FAULTS)), FAULTS)).count(False)
        print(f"{len(FAULTS) - missed} of {len(FAULTS)} faults caught")
        return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
