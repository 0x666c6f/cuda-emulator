#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A W25 prefill pass through the ring of activations, against Sparkplug's CPU reference and within its shadow's tolerance.

  check.py SPARKPLUG_ROOT

See README.md. Exit status: 0 pass, 1 fail, 2 a missing prerequisite or a wrong source.
"""
from array import array
from concurrent.futures import ThreadPoolExecutor
import hashlib
from math import inf, isfinite, isnan, sqrt
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CUDA = "crates/sparkplug-cuda/"
RING = CUDA + "kernels/k07_ring.cu"
FLAGS = "-std=c++17 -O2 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -pthread".split()
RAN = "0 | expert ring, expert reduce_norm | changed outside y, out and h: nothing\n"
REL = 5e-3  # shadow.rs, for y and out of an expert kernel
WIDTH, SLOT = {"y": 4, "out": 2}, 768 * 4
FAULTS = {
    "early": ("(uint64_t)place * (kChunk * kMid)", "(uint64_t)(first || place == 0u ? place : place - 1u) * (kChunk * kMid)"),
    "reverse": ("for (uint32_t g = 0; g < 4u; g++) {", "for (uint32_t g = 4u; g-- > 0u;) {"),
}


def invalid(why):
    print(f"INVALID_CASE: {why}")
    sys.exit(2)


def floats(name, content):
    """FP32 values, or BF16 ones widened."""
    if WIDTH[name] == 2:
        wide = bytearray(2 * len(content))
        wide[2::4], wide[3::4] = content[0::2], content[1::2]
        content = bytes(wide)
    return array("f", content)


def distance(name, got, want):
    """norm_stats of shadow.rs: the L2 norm of the difference over the reference's. Infinite if that test must refuse the values."""
    d2 = w2 = dot = 0.0
    for g, w in zip(floats(name, got), floats(name, want), strict=True):
        if not (isfinite(g) and isfinite(w)):
            if g != w and not (isnan(g) and isnan(w)):
                return inf
            continue
        d2 += (g - w) * (g - w)
        w2 += w * w
        dot += g * w
    return inf if dot < 0 else sqrt(d2 / w2) if w2 else sqrt(d2)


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

    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(4) as pool:
        folder = Path(directory)
        failed = []

        def judge(name, right, got):
            print(f"{name}: {got}: " + ("as predicted" if right else "NOT AS PREDICTED"))
            failed.extend([] if right else [name])

        # The expected bytes come first, from no code of a kernel or the emulator, and must be the frozen ones.
        subprocess.run(["g++", *FLAGS, HERE / "expected.cpp", "-o", folder / "expected"], check=True, timeout=120)
        print(subprocess.run([folder / "expected"], cwd=folder, check=True, timeout=120, capture_output=True, text=True).stdout, end="")
        want = {}
        for digest, name in map(str.split, (HERE / "frozen.sha256").read_text().splitlines()):
            want[name] = (folder / name).read_bytes()
            if hashlib.sha256(want[name]).hexdigest() != digest:
                print(f"FAIL: {name} does not have the frozen bytes")
                return 1

        def program(name, fault=None):
            """The probe over private copies of the pinned files, the ring's perhaps with a fault."""
            here = folder / f"build-{name}"
            for path, content in files.items():
                if fault and path == RING:
                    if content.count(fault[0].encode()) != 1:
                        invalid(f"not once in {path}: {fault[0]}")
                    content = content.replace(fault[0].encode(), fault[1].encode())
                (here / path).parent.mkdir(parents=True, exist_ok=True)
                (here / path).write_bytes(content)
            includes = [ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include", *(here / CUDA / x for x in ("kernels", "shim", "include"))]
            command = ["g++", *FLAGS, *(f"-I{x}" for x in includes)]
            traced = "-Dspk_launched=traced_launch", f'-DK07_SOURCE="{here / RING}"'
            subprocess.run([*command, *traced, "-c", HERE / "probe.cpp", ROOT / "tests/k07_ring/ring.cpp"], cwd=here, check=True, timeout=240)
            others = ROOT / "adapters/sparkplug/runtime.cpp", ROOT / "emu/cuda_emu.cpp"
            subprocess.run([*command, "probe.o", "ring.o", *others, "-o", "probe"], cwd=here, check=True, timeout=240)
            return here / "probe"

        def run(probe, name, seed=1, sms=3):
            """What the call leaves in y and out, or None if it does not end as it should."""
            got = subprocess.run([probe, str(seed), str(sms), f"{name}-"], cwd=folder, capture_output=True, text=True, timeout=240)
            if got.returncode or got.stderr or got.stdout != RAN:
                print(name, got)
                return None
            return {x: (folder / f"{name}-{x}").read_bytes() for x in WIDTH}

        faulty = {name: pool.submit(lambda n=name, f=fault: run(program(n, f), n)) for name, fault in FAULTS.items()}
        probe = program("right")
        runs = [run(probe, "one"), run(probe, "two", 2, 1)]
        faulty = {name: job.result() for name, job in faulty.items()}
        if None in runs or None in faulty.values():
            print("FAIL: a call did not end as it should")
            return 1

        judge("both seeds", runs[0] == runs[1], "the same bytes" if runs[0] == runs[1] else "other bytes")
        for name in WIDTH:
            rel = distance(name, runs[0][name], want[name])
            judge(f"{name} meets the reference", rel <= REL, f"rel {rel:.3e}")

            rel, wrong = (distance(name, faulty["early"][name], want[x]) for x in (name, f"{name}_early"))
            judge(f"{name}, W2 reads one place too early", rel > REL >= wrong,
                  f"rel {rel:.3e}, and {wrong:.3e} from the wrong answer predicted for it")

            # Not a fault this criterion can find: only rounding changes.
            rel, bits = distance(name, faulty["reverse"][name], want[name]), faulty["reverse"][name] != runs[0][name]
            judge(f"{name}, scale groups in reverse", rel <= REL and bits, f"rel {rel:.3e}, other bytes: {bits}")

        # The comparison itself: the route that adds least to y is left out, and one value is a NaN.
        y = want["y"]
        norms = {at: sum(v * v for v in array("f", y[at:at + SLOT])) for at in range(0, len(y), SLOT)}
        least = min((n, at) for at, n in norms.items() if n)[1]
        rel = distance("y", y[:least] + bytes(SLOT) + y[least + SLOT:], y)
        judge("y without its smallest route is refused", rel > REL, f"rel {rel:.3e}")
        rel = distance("y", y[:least] + b"\0\0\xc0\x7f" + y[least + 4:], y)
        judge("y with a NaN is refused", rel == inf, f"rel {rel}")
    print("FAIL: " + ", ".join(failed) if failed else "PASS")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
