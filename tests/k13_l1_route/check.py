#!/usr/bin/env python3
"""Run the drafter's screen (L1) through Sparkplug's K13 entry on the CPU emulator.

  check.py SPARKPLUG_ROOT [--falsify]

The cases, their expected bytes and the driver are those of tests/l1_route; here K13's spk_k_head_screen makes the call,
and the core supplies the primitives. Exit 4: all as predicted and K13 lacks spk_linear_launch (K03) and nothing else.
Exit 1: something changed. --falsify adds broken copies. README.md says what this does and does not show.
"""
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from k13_screen_rows import check as k13  # noqa: E402
from l1_route import check as l1  # noqa: E402

SOURCES = {**k13.SOURCES, **{l1.CUDA + name: digest for name, digest in l1.SOURCES.items()}}
# {the core's switch: the names of l1_route's own that it replaces}. Its __noinline__ stays.
CORE = {
    "SPARKPLUG_EMU_SHORT2": "short2",
    "SPARKPLUG_EMU_SHFL_DOWN_SYNC": "shfl_down_sync",
    "SPARKPLUG_EMU_ENABLE_SYNCTHREADS_OR": "syncthreads_or",
    "SPARKPLUG_EMU_ENABLE_DSUB_RN": "dsub_rn",
}
OPEN = {"spk_linear_launch"}
PLAIN, CONFIDENCE, SAMPLED, MMA = "a draft without confidence", "a draft with confidence", "a sampled draft", "a head off the 4-bit integer path"
# {(case, K13_CALL): (exit code, text of the message)}. Status 4 comes back from a call that ran no L1 kernel.
REFUSED = {
    (CONFIDENCE, ""): (-6, "REFUSED: expf of a draft's confidence ("),
    (SAMPLED, ""): (-6, "REFUSED: k_pick_draw"),
    (MMA, ""): (-6, "REFUSED: k_rescore_mma"),
    (PLAIN, "full"): (5, "REFUSED: spk_linear_launch (K03) is not linked"),
    (PLAIN, "x"): (0, "L1: needs x, "),
    (PLAIN, "untagged x"): (0, "K13 screen: needs x"),
}
# A broken k13_head.cu that does not know the tag: a tagged call without x is then refused by K13's own screen, not by L1
TAG_IGNORED = ("a->reserved == SPK_M2_HEAD_DRAFT", "a->reserved == ~SPK_M2_HEAD_DRAFT")


class Bench:
    def __init__(self, folder, sparkplug):
        for part in ("l1", "k13"):
            (folder / part).mkdir()
        self.folder, self.l1, self.k13 = folder, l1.Bench(folder / "l1", sparkplug), k13.Bench(folder / "k13", sparkplug, [])
        self.head_source = (sparkplug / k13.CUDA / "kernels/k13_head.cu").read_text()
        self.screen = self.k13.screen("screen")

    def route(self, name, change=None, without=None):
        """The object of l1_route's driver with K13's entry. Without a switch the compiler has to miss what it gives."""
        copy = self.l1.copy(name, change).replace("L1_SOURCE", "L1_COPY")
        switches = [f"-DL1_WITHOUT_{own}" for own in CORE.values()] + [f"-D{switch}" for switch in CORE if switch != without]
        command = [*self.l1.compiler, "-DSPARKPLUG_EMU_ATOMIC_AND_U32", *switches, copy, f'-DL1_SOURCE="{HERE / "entry.inc"}"', "-c", l1.HERE / "route.cpp", "-o",
                   self.folder / f"{name}.o"]
        return subprocess.run(command, capture_output=True, text=True), self.folder / f"{name}.o"

    def head(self, name, *more, change=None):
        source = self.folder / f"{name}.cu"
        text = self.head_source
        if change:
            if text.count(change[0]) != 1:
                sys.exit(f"INVALID_CASE: '{change[0]}' is in k13_head.cu {text.count(change[0])} times")
            text = text.replace(*change)
        source.write_text(text)
        subprocess.run([*self.k13.compiler, *more, f'-DK13_HEAD_SOURCE="{source}"', "-c", HERE / "head.cpp", "-o", self.folder / f"{name}.o"], check=True)
        return self.folder / f"{name}.o"

    def link(self, name, *objects):
        return subprocess.run(["g++", *objects, self.screen, *self.l1.common, "-o", self.folder / name], capture_output=True, text=True), self.folder / name

    def run(self, program, inputs, fill, seed, call=""):
        """Its own files for each run, so that runs can overlap"""
        with tempfile.TemporaryDirectory(dir=self.folder) as d:
            given, out = Path(d) / "inputs", Path(d) / "out"
            given.write_bytes(inputs)
            ran = subprocess.run([program, given, out, str(seed), str(fill)], capture_output=True, text=True, timeout=300, env={**os.environ, "K13_CALL": call})
            return ran, out.read_bytes() if out.exists() else b""


def main():
    if len(sys.argv) < 2 or sys.argv[2:] not in ([], ["--falsify"]):
        sys.exit(__doc__)
    sparkplug, falsify, wrong = Path(sys.argv[1]).resolve(), bool(sys.argv[2:]), 0
    for name, digest in SOURCES.items():
        if hashlib.sha256((sparkplug / name).read_bytes()).hexdigest() != digest:
            sys.exit(f"INVALID_CASE: {name} is not the pinned one")
    inputs = {name: case.inputs() for name, case in l1.CASES.items()}
    want = {(name, fill): case.expected(fill) for name, case in l1.CASES.items() for fill in l1.FILLS}
    whole = {fill: b"".join(b"".join(want[name, fill].values()) for name in l1.CASES) for fill in l1.FILLS}
    for key, data in {"inputs": b"".join(inputs.values()), **whole}.items():
        if hashlib.sha256(data).hexdigest() != l1.FROZEN[key]:
            sys.exit(f"INVALID_CASE: {key} does not have l1_route's frozen digest")

    def report(right, text):
        nonlocal wrong
        wrong += not right
        print(f"{'as predicted' if right else 'CHANGED'}: {text}")

    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(4) as pool:
        bench = Bench(Path(d), sparkplug)
        # The driver as it is, and without each switch of the core
        built = {without: pool.submit(bench.route, f"route{i}", without=without) for i, without in enumerate([None, *CORE])}
        head, gate = pool.submit(bench.head, "head"), pool.submit(bench.head, "gate", "-DK13_LINK_GATE")
        for without, (ran, _) in ((k, v.result()) for k, v in built.items()):
            names, places = l1.MISSING[CORE[without]] if without else (set(), {})
            missed, lines = set(), {}
            for file, line, text in re.findall(r"^(\S+?):(\d+):\d+: error: (.*)$", ran.stderr, re.M):
                said = set(re.findall(r"[‘'](\w+)[’'] (?:was not declared|does not name a type)", text)) & names
                if said:
                    missed |= said
                    lines.setdefault(Path(file).name, set()).add(int(line))
            right = bool(ran.returncode) == bool(without) and missed == names and lines == places
            report(right, f"without {without or 'nothing'}: exit {ran.returncode}, missing {sorted(missed)} at {({f: sorted(n) for f, n in lines.items()})}")
        route = built[None].result()[1]

        linked, _ = bench.link("open", gate.result(), route)
        missing = set(re.findall(r"undefined reference to [`'‘](\w+)", linked.stderr))
        other = re.search(r"\berror: (?!ld returned)|multiple definition", linked.stderr)
        report(linked.returncode and missing == OPEN and not other, f"K13 with its screen and L1, unresolved: {sorted(missing)}")
        linked, program = bench.link("route", head.result(), route)
        if linked.returncode:
            sys.exit(linked.stderr)

        runs = {(fill, seed): pool.submit(bench.run, program, b"".join(inputs.values()), fill, seed) for fill in l1.FILLS for seed in l1.SEEDS}
        for (fill, seed), future in runs.items():
            ran, got = future.result()
            report(ran.returncode == 0 and got == whole[fill], f"{len(inputs)} cases, fill {fill:#x}, seed {seed}: exit {ran.returncode}, {len(got)} bytes, {'equal' if got == whole[fill] else 'DIFFERENT'} {ran.stderr.strip()}")

        cases = {**l1.CASES, **{name: case for name, (case, _) in l1.REFUSED.items()}}
        runs = {(key, seed): pool.submit(bench.run, program, cases[key[0]].inputs(), l1.FILLS[0], seed, key[1]) for key in REFUSED for seed in l1.SEEDS}
        for ((name, call), seed), future in runs.items():
            (code, text), (ran, got) = REFUSED[name, call], future.result()
            # A returned status: 4, then no launch in L1's log
            right = ran.returncode == code and text in ran.stderr and (got[:8] == b"\4\0\0\0\0\0\0\0" if code == 0 else not got)
            report(right, f"{name}{f' ({call})' if call else ''}, seed {seed}: exit {ran.returncode}, {ran.stderr.strip()}")

        if falsify:
            broken = {name: pool.submit(bench.route, f"l1 {name}".replace(" ", "_"), change=(file, old, new)) for name, (file, old, new, _) in l1.BROKEN.items()}
            programs = {name: (bench.link(f"broken{i}", head.result(), future.result()[1]), l1.BROKEN[name][3]) for i, (name, future) in enumerate(broken.items())}
            for name, ((linked, program), places) in programs.items():
                if linked.returncode:
                    sys.exit(linked.stderr)
                found = {}
                for case, future in {case: pool.submit(bench.run, program, inputs[case], l1.FILLS[0], l1.SEEDS[0]) for case in l1.CASES}.items():
                    ran, got = future.result()
                    field = f"exit {ran.returncode}: {ran.stderr.strip()}" if ran.returncode else l1.first_wrong(want[case, l1.FILLS[0]], got)
                    if field:
                        found[case] = field
                report(found == places, f"broken copy '{name}': first wrong field {found}")
            linked, program = bench.link("untagged", bench.head("untagged", change=TAG_IGNORED), route)
            if linked.returncode:
                sys.exit(linked.stderr)
            ran, _ = bench.run(program, inputs[PLAIN], l1.FILLS[0], l1.SEEDS[0], "x")
            right = ran.returncode == 0 and REFUSED[PLAIN, "untagged x"][1] in ran.stderr
            report(right, f"broken copy 'the tag is ignored', {PLAIN} (x): exit {ran.returncode}, {ran.stderr.strip()}")
    if wrong:
        print("K13 L1 ROUTE CHANGED")
        return 1
    print("K13 L1 ROUTE MATCHES; K13 LINK OPEN: only spk_linear_launch is missing")
    return 4


if __name__ == "__main__":
    sys.exit(main())
