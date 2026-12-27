#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sparkplug's refusals of a scratch smaller than the expert ring, on the CPU emulator.

  check.py SPARKPLUG_ROOT

See README.md. Exit status: 0 pass, 1 fail, 2 a missing prerequisite or a wrong source.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CUDA = "crates/sparkplug-cuda/"
K06, K07, K08 = (CUDA + "kernels/" + x for x in ("k06_experts.cu", "k07_ring.cu", "k08_s2.cu"))
FLAGS = "-std=c++17 -O2 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off".split()

ROSTER = ("240 rows, room for 9, W25 prefill", "240 rows, the ring's room, W25 prefill", "3 rows, room for 2, W25 decode",
          "3 rows, room for 2, W25 prefill", "3 rows, room for 2, MXFP4")
FINISHED = "room for 231 rows, a finished pass: "


def refused(message, changed=""):
    return f"4 | {message} |  | {changed}"  # SPK_E_INVALID, nothing launched


def accepted(launches, changed):
    return f"0 |  | {launches}, expert reduce_norm | {changed}"


def ring(slots):
    return f"K07 ring: h has room for {slots} slots, the ring needs 2304, or the experts are not W25 [4096, 768]"


SMALL, STEP, DRAFT = ring(90), ring(20), "K08 mxfp4_moe: h has room for 2 of 3 rows"
SIZE = "expert record size does not match the geometry"
WANT = (refused(SMALL), accepted("expert ring", "h, y, out"), "yes", refused(STEP), refused(STEP), refused(DRAFT))

# Each fault: the file, the text, its replacement, and what each changed line says, by its place in WANT. Kernels other
# than the ring's and the reduction are named and not run, so with them y keeps its fill and the pass is not finished.
# A second pass over the same slots changes no byte.
CHECK = "  if (a->chunk_rows != 0 && a->chunk_rows < a->rows) {"
GEMM, LINES = "expert W1 gemm, expert W2 gemm", "expert W1 lines, expert W2 lines"
FAULTS = {
    "the chunk_rows check removed": (K06, CHECK, "  if (false) {", {
        0: accepted(GEMM, "out"), 1: accepted(GEMM, ""), 2: "no", 3: accepted(LINES, ""), 4: accepted(GEMM, ""),
        5: refused("K08 mxfp4_moe: " + SIZE)}),
    "MXFP4 not refused there": (K06, 'SPK_REQUIRE(rt, FMT == X_W25, "%s: h has', 'SPK_REQUIRE(rt, true, "%s: h has', {
        5: refused("K07 ring: expert format 19")}),
    "the ring takes any room": (K07, "(uint64_t)a->chunk_rows * a->top_k >= kRing * kChunk", "true", {
        0: accepted("expert ring", "h, y, out"), **{i: accepted("expert ring", "") for i in (1, 3, 4)}}),
    "the ring wants a place more": (K07, "a->top_k >= kRing * kChunk", "a->top_k >= (kRing + 1u) * kChunk", {1: refused(ring(2310)), 2: "no"}),
    "spk_s2_takes says yes": (K08, "return w.aux > 2u;", "return true;", {5: refused("K08 S2: " + SIZE)}),
    "a write before the refusal": (K06, CHECK, CHECK + " ++*(uint32_t*)a->y;", {
        0: refused(SMALL, "y"), 3: refused(STEP, "y"), 4: refused(STEP, "y"), 5: refused(DRAFT, "y")}),
}


def invalid(why):
    print(f"INVALID_CASE: {why}")
    sys.exit(2)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sparkplug, files = Path(sys.argv[1]).resolve(), {}
    for listing in HERE / "consumer.sha256", ROOT / "adapters/sparkplug/source.sha256":
        for digest, name in map(str.split, listing.read_text().splitlines()):
            if not (sparkplug / name).is_file():
                invalid(f"{name} is missing")
            files[name] = (sparkplug / name).read_bytes()
            if hashlib.sha256(files[name]).hexdigest() != digest:
                invalid(f"{name} is not the pinned one")

    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(6) as pool:
        folder = Path(directory)

        def program(item):
            """The five calls over private copies of the pinned files, one of them perhaps with a fault."""
            i, fault = item
            here = folder / str(i)
            for name, data in files.items():
                if fault and name == fault[0]:
                    if data.count(fault[1].encode()) != 1:
                        invalid(f"not once in {name}: {fault[1]}")
                    data = data.replace(fault[1].encode(), fault[2].encode())
                (here / name).parent.mkdir(parents=True, exist_ok=True)
                (here / name).write_bytes(data)
            includes = [ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include", *(here / CUDA / x for x in ("kernels", "shim", "include"))]
            command = ["g++", *FLAGS, *(f"-I{x}" for x in includes)]
            traced = HERE / "probe.cpp", HERE / "s2.cpp", ROOT / "tests/k07_ring/ring.cpp"
            traced = "-Dspk_launched=traced_launch", f'-DK07_SOURCE="{here / K07}"', "-c", *traced
            subprocess.run([*command, *traced], cwd=here, check=True, timeout=240)
            others = ROOT / "adapters/sparkplug/runtime.cpp", ROOT / "emu/cuda_emu.cpp"
            subprocess.run([*command, "probe.o", "s2.o", "ring.o", *others, "-o", "probe"], cwd=here, check=True, timeout=240)
            runs = [subprocess.run([here / "probe", str(seed)], capture_output=True, text=True, timeout=120) for seed in ((1,) if fault else (1, 2))]
            return [f"exit {r.returncode} {r.stderr}" if r.returncode or r.stderr else r.stdout for r in runs]

        results = list(pool.map(program, enumerate([None, *(x[:3] for x in FAULTS.values())])))

    def expected(changes):
        lines = [changes.get(i, x) for i, x in enumerate(WANT)]
        names = [ROSTER[0] + " | ", ROSTER[1] + " | ", FINISHED, *(x + " | " for x in ROSTER[2:])]
        return "".join(f"{name}{line}\n" for name, line in zip(names, lines))

    print(results[0][0], end="")
    failed = [f"seed {i}" for i, got in enumerate(results[0], 1) if got != expected({})]
    for (name, fault), (got,) in zip(FAULTS.items(), results[1:]):
        right = got == expected(fault[3])
        failed += [] if right else [name]
        print(f"caught where predicted: {name}" if right else f"NOT AS PREDICTED: {name}\n{got}")
    print("FAIL: " + ", ".join(failed) if failed else f"PASS {len(FAULTS)} faults")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
