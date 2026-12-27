#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run Sparkplug's unchanged K06 batch kernel (k06_batch.cu) on the CPU emulator.

  check.py SPARKPLUG_ROOT [--falsify]

See README.md. --falsify also builds broken copies of the kernel, outside the checkout, and checks in which case
and output each one shows. Exit status: 0 pass, 1 fail, 2 a missing prerequisite or a wrong source.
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
CUDA = Path("crates/sparkplug-cuda")
KERNEL = CUDA / "kernels/k06_batch.cu"
KERNEL_SHA256 = "09f07c17880414399254adf26bc5b149c06f751e8e83945104fa9b7548ab1408"
# h and y of the ten routes of the case that depends neither on the host's tanhf nor on the order of a tensor sum
FROZEN = "63725fc6742f8f4f9d4f1f3fd218e6ac8c4a99a361f1e616e5749451e725f52f"
CASES = "impulse", "window", "edges"
FLAGS = ("-std=c++17 -O2 -Wall -Wno-unused-variable -Wno-unknown-pragmas -Wno-attributes -fno-strict-aliasing -U_FORTIFY_SOURCE "
         "-fno-extern-tls-init -ffp-contract=off").split()

# Each fault: the text, its replacement, how often the text is there, and for each case the output that must be wrong
# first (None: the case passes; "signal": the process dies in it). W1 writes h, W2 writes y. `impulse` cannot see a
# rounding or an order of additions.
FAULTS = {
    "scale and sum fused": ("acc[0] += __fmul_rn(s0, c[0]);", "acc[0] = fmaf(s0, c[0], acc[0]);", 1, (None, "h", "h")),
    "tensor chain in reverse": ("w25_fragment(a, w0, w1, u);\n    const uint32_t b[2] = {x[u], x[4u + u]};",
                                "w25_fragment(a, w0, w1, 3u - u);\n    const uint32_t b[2] = {x[3u - u], x[7u - u]};", 1, (None, "h", "h")),
    "eight sums closed in index order": ("((acc[0][i] + acc[1][i]) + (acc[4][i] + acc[5][i])) + ((acc[2][i] + acc[3][i])",
                                         "((acc[0][i] + acc[1][i]) + (acc[2][i] + acc[3][i])) + ((acc[4][i] + acc[5][i])", 1, (None, "h", "h")),
    "halves of the columns swapped": ("{x[u], x[4u + u]}", "{x[4u + u], x[u]}", 1, ("h", "h", "h")),
    "a transpose step lost": ("uint32_t b = 4u; b > 0u", "uint32_t b = 2u; b > 0u", 1, ("h", "h", "h")),
    "groups 0 to 3 of the second row": ("tb[4u + (g & 3u)]", "tb[g & 3u]", 1, ("h", "h", "h")),
    "rotation wrong above row 31": ("o & 32u ? ~walsh : walsh", "walsh", 1, ("h", "h", "h")),
    "rotation without its signs": ("lo = (uint32_t)p.wht_mask,", "lo = 0u,", 1, ("h", "h", "h")),
    "a token past the window taken": ("t < p.rows && s < p.top_k", "s < p.top_k", 1, (None, None, "signal")),
    "a slot past the window taken": ("t < p.rows && s < p.top_k", "t < p.rows", 1, (None, None, "h")),
    "an expert that does not exist taken": ("j >= it.n_ent || it.expert >= p.n_experts", "j >= it.n_ent", 1, (None, None, "h")),
    "the ninth route lost": ("(c + kRoutes - 1u) / kRoutes", "c / kRoutes", 1, ("h", "h", "h")),
    "no route's mark missing": ("[(uint64_t)i * p.k_lat] = kAbsent", "[(uint64_t)i * p.k_lat] = 0u", 1, ("y", "y", "y")),
    "the other queue not reset": ("if (blockIdx.x == 0u) *p.other = 0u;", "", 2, ("queue", "queue", "queue")),
    "one window buffer in place of two": ("xs[(l & 1u) * kW2Xs + route_at", "xs[route_at", 1, ("y", "y", "y")),
    "weight of the item's first route": ("p.g_weight[it.ent0 + j]", "p.g_weight[it.ent0]", 1, ("y", "y", "y")),
    "rows 8 to 15 of a tile not written": ("      y[q + 8u] = v[2u + r] * wg * 4.0f;\n", "", 1, ("y", "y", "y")),
    "no barrier before the epilogue": ("/* on its way during the epilogue */\n    __syncthreads();", "", 1, ("h", "h", "h")),
}


def invalid(why):
    print(f"INVALID_CASE: {why}")
    sys.exit(2)


def build(out, sparkplug, kernel, *extra):
    cuda = sparkplug / CUDA
    includes = [ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include", *(cuda / x for x in ("kernels", "shim", "include"))]
    if (ROOT / "emu/launch_ex.h").exists():
        extra += ("-DK06_SHARED_LAUNCH",)
    subprocess.run(["g++", *FLAGS, *extra, *(f"-I{x}" for x in includes), f'-DK06_SOURCE="{kernel}"', HERE / "check.cpp", HERE / "reference.cpp",
                    ROOT / "adapters/sparkplug/runtime.cpp", ROOT / "emu/cuda_emu.cpp", "-o", out], check=True, timeout=120)
    return out


def execute(program, *mode):
    return subprocess.run([program, *mode], capture_output=True, timeout=120)


def places(output, status):
    """For each case the output that is wrong first, or None."""
    found = dict(re.findall(r"^(\w+): (?:call \d )?(\w+)", output, re.M))
    return tuple(None if found.get(case) == "MATCH" else found.get(case, "signal" if status < 0 else "no result") for case in CASES)


def main():
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["--falsify"]):
        sys.exit(__doc__)
    sparkplug = Path(sys.argv[1]).resolve()
    text = (sparkplug / KERNEL).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != KERNEL_SHA256:
        invalid(f"{KERNEL} is not the pinned one")
    if subprocess.run(["sha256sum", "--strict", "--quiet", "-c", ROOT / "adapters/sparkplug/source.sha256"], cwd=sparkplug).returncode:
        invalid("a header is not the pinned one")
    if "SPARKPLUG_EMU_ATOMIC_ADD_U32" not in (ROOT / "emu/cuda_builtins.h").read_text():
        invalid("emu/cuda_builtins.h has no opt-in atomicAdd, which both kernels need")
    shared = (ROOT / "emu/launch_ex.h").exists()
    print("launch: " + ("spk_launch_alone of common.cuh, over emu/launch_ex.h" if shared else
                        "a stand-in of this test. spk_launch_alone and its launch configuration are NOT_RUN"))

    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(6) as pool:
        folder = Path(directory)
        default = pool.submit(build, folder / "default", sparkplug, sparkplug / KERNEL, "-DK06_DEFAULT_HINT")
        program = build(folder / "k06", sparkplug, sparkplug / KERNEL)
        jobs = {mode: pool.submit(execute, program, mode) for mode in ("open", "expected", "refusals", "one_route", "unregistered")}
        jobs["default hint"] = pool.submit(execute, default.result(), "one_route")
        done = {mode: job.result() for mode, job in jobs.items()}
        print(done["open"].stdout.decode() + done["refusals"].stdout.decode(), end="")
        failed = [mode for mode in ("open", "expected", "refusals", "one_route") if done[mode].returncode]
        if hashlib.sha256(done["expected"].stdout).hexdigest() != FROZEN:
            failed.append("frozen digest")
        if "impulse: 0 open tanhf, 0 open sums" not in done["open"].stdout.decode():
            failed.append("impulse is no longer closed")
        for mode, message in (("unregistered", "an __ldg of what is no weight"), ("default hint", "an instruction the emulator does not have")):
            stopped = done[mode].returncode == -signal.SIGABRT and message in done[mode].stderr.decode()
            print(f"{mode}: " + ("stopped, as it must" if stopped else "NOT stopped as expected"))
            failed += [] if stopped else [mode]
        if failed:
            print("FAIL: " + ", ".join(failed))
            return 1
        if len(sys.argv) == 2:
            return 0

        def fault(item):
            i, (old, new, times, _) = item
            if text.count(old) != times:
                return f"the text is there {text.count(old)} times", None
            source = folder / f"fault{i}.cu"
            source.write_text(text.replace(old, new))
            output = execute(build(folder / f"fault{i}", sparkplug, source), "")
            died = f"signal {-output.returncode}" if output.returncode < 0 else ""
            return output.stdout.decode() + output.stderr.decode() + died, places(output.stdout.decode(), output.returncode)

        missed = 0
        for (name, (*_, want)), (output, got) in zip(FAULTS.items(), pool.map(fault, enumerate(FAULTS.values()))):
            missed += got != want
            print(f"{'caught' if got == want else 'FALSIFIER_MISSED'}: {name}: " + "; ".join(output.split("\n")).strip("; "))
        print(f"{len(FAULTS) - missed} of {len(FAULTS)} faults caught where they must show")
        return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
