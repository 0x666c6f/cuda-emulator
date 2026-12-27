#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A W25 prefill pass through the ring of activations and one that keeps them all, against the same frozen bytes.

  check.py SPARKPLUG_ROOT

See README.md. Exit status: 0 pass, 1 fail, 2 a missing prerequisite or a wrong source.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CUDA = "crates/sparkplug-cuda/"
GEMM, RING, COMMON = (CUDA + "kernels/" + x for x in ("k06_experts.cu", "k07_ring.cu", "common.cuh"))
# The program has a tanhf of its own: -fno-builtin-tanhf.
FLAGS = "-std=c++17 -O2 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -fno-builtin-tanhf -pthread".split()
CLAMP_TANH = r"__device__ __forceinline__ float clamp_tanh\(float x, const ClampP& c\) \{\n.*?\n\}\n"
LAUNCHES = {"whole": "expert W1 gemm, expert W2 gemm, expert reduce_norm", "ring": "expert ring, expert reduce_norm"}
SLOTS = {"whole": 2560, "ring": 2310}

# Each fault: the side, the file, the text, its replacement, then how many rows of h, slots of y and tokens of out must
# differ, and what must change outside them. README.md says where the counts come from.
QUEUE_EMPTY = "  if (tid == 0) {\n    __threadfence();\n"
FAULTS = {
    "a chunk of the ring stops at 95 routes": (
        "ring", RING, "c.n_ent = min(kChunk, ", "c.n_ent = min(kChunk - 1u, ", 8, 8, 7, "nothing"),
    "the ring adds a window's scale groups in reverse": (
        "ring", RING, "for (uint32_t g = 0; g < 4u; g++) {", "for (uint32_t g = 4u; g-- > 0u;) {", 832, 839, 235, "nothing"),
    "a chunk in the next place": ("ring", RING, "place = ch % kRing,", "place = (ch + 1u) % kRing,", 1123, 0, 0, "nothing"),
    "a value written behind the ring": (
        "ring", RING, QUEUE_EMPTY, QUEUE_EMPTY + "    p.h[2310u * kMid] = 0u;\n", 0, 0, 0, "h guard"),
    "an item of the GEMM stops a route early": (
        "whole", GEMM, "cnt = min(X::Rows, ", "cnt = min(X::Rows - 1u, ", 8, 17, 16, "nothing"),
    "the GEMM adds a window's scale groups in reverse": (
        "whole", GEMM, "for (uint32_t gl = 0; gl < kw / 64u; gl++) {", "for (uint32_t gl = kw / 64u; gl-- > 0u;) {", 832, 839, 235, "nothing"),
}
APPROXIMATE = "a tanhf argument from 0.6 on: the device's approximate instructions"
NO_PTX = "an instruction the emulator does not have"


def invalid(why):
    print(f"INVALID_CASE: {why}")
    sys.exit(2)


def line(side, h=0, y=0, out=0, outside="nothing"):
    """A run's whole output, as a pattern."""
    return rf"{side}: 0 \| {LAUNCHES[side]} \| differ: h {h} of {SLOTS[side]}, y {y} of 2560, out {out} of 256 \| outside: {outside}\n"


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
    frozen = {name: digest for digest, name in map(str.split, (HERE / "frozen.sha256").read_text().splitlines())}

    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(6) as pool:
        folder = Path(directory)
        failed = []

        def judge(name, right, got=""):
            print(f"{name}: " + ("as predicted" if right else f"NOT AS PREDICTED\n{got}"))
            failed.extend([] if right else [name])

        # The expected bytes come first, from no code of a kernel or the emulator, and must be the frozen ones.
        data = folder / "data"
        data.mkdir()
        sources = HERE / "expected.cpp", ROOT / "tests/k07_ring/reference.cpp", ROOT / "tests/k06_line/reference.cpp"
        subprocess.run(["g++", *FLAGS, *sources, "-o", folder / "expected"], check=True, timeout=120)
        print(subprocess.run([folder / "expected"], cwd=data, check=True, timeout=120, capture_output=True, text=True).stdout, end="")

        def not_frozen(flip=None):
            """The files whose digest is not the frozen one, with a bit of the file `flip` changed first."""
            found = []
            for name, digest in frozen.items():
                content = bytearray((data / name).read_bytes())
                if name == flip:
                    content[len(content) // 2] ^= 1
                found += [] if hashlib.sha256(content).hexdigest() == digest else [name]
            return found

        if not_frozen():
            print(f"FAIL: not the frozen bytes: {', '.join(not_frozen())}")
            return 1
        judge("one bit changed in any of the eight files", all(pool.map(lambda name: not_frozen(name) == [name], frozen)))

        def program(name, fault=None, *extra):
            """The probe over private copies of the pinned files, one of them perhaps with a fault."""
            here = folder / name
            for path, content in files.items():
                if fault and path == fault[0]:
                    if content.count(fault[1].encode()) != 1:
                        invalid(f"not once in {path}: {fault[1]}")
                    content = content.replace(fault[1].encode(), fault[2].encode())
                (here / path).parent.mkdir(parents=True, exist_ok=True)
                (here / path).write_bytes(content)
            (here / "clamp_tanh.inc").write_text(re.search(CLAMP_TANH, files[COMMON].decode(), re.S)[0])
            includes = [here, ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include",
                        *(here / CUDA / x for x in ("kernels", "shim", "include"))]
            command = ["g++", *FLAGS, *(f"-I{x}" for x in includes)]
            traced = "-Dspk_launched=traced_launch", f'-DK07_SOURCE="{here / RING}"', *extra, "-c", HERE / "probe.cpp", \
                ROOT / "tests/k07_ring/ring.cpp"
            subprocess.run([*command, *traced], cwd=here, check=True, timeout=240)
            others = ROOT / "adapters/sparkplug/runtime.cpp", ROOT / "emu/cuda_emu.cpp"
            subprocess.run([*command, "probe.o", "ring.o", *others, "-o", "probe"], cwd=here, check=True, timeout=240)
            return here / "probe"

        def run(probe, side, seed=1, sms=3, clamp=16):
            return subprocess.run([probe, side, str(seed), str(sms), str(clamp)], cwd=data, capture_output=True, text=True, timeout=240)

        def matches(got, pattern):
            return not got.returncode and not got.stderr and re.fullmatch(pattern, got.stdout)

        def stopped(got, why):
            return got.returncode == -signal.SIGABRT and why in got.stderr and not got.stdout

        faulty = [pool.submit(lambda i=i, f=f: run(program(f"fault{i}", f[1:4]), f[0])) for i, f in enumerate(FAULTS.values())]
        raw = pool.submit(lambda: run(program("raw", None, "-DRAW_PTX"), "whole"))
        probe = program("probe")
        passes = {(side, seed, sms): pool.submit(run, probe, side, seed, sms) for side in LAUNCHES for seed, sms in ((1, 3), (2, 1))}
        beyond = {side: pool.submit(run, probe, side, clamp=4) for side in LAUNCHES}

        for (side, seed, sms), job in passes.items():
            got = job.result()
            print(f"seed {seed}, {sms} SMs: {got.stdout}", end="")
            judge(f"{side}, seed {seed}", matches(got, line(side)), got)
        for (name, fault), job in zip(FAULTS.items(), faulty):
            judge(name, matches(job.result(), line(fault[0], *fault[4:])), job.result())
        judge("the GEMM's PTX left in stops", stopped(raw.result(), NO_PTX), raw.result())
        for side, job in beyond.items():
            judge(f"{side}, a clamp of 4 stops", stopped(job.result(), APPROXIMATE), job.result())
    print("FAIL: " + ", ".join(failed) if failed else f"PASS {len(FAULTS)} faults")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
