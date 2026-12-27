#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run Sparkplug's unchanged k07_ring.cu, W25 prefill through a ring of activations, on the CPU emulator.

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
KERNEL = CUDA / "kernels/k07_ring.cu"
# What adapters/sparkplug/source.sha256 does not pin.
PINNED = {
    KERNEL: "0a5d51827f1a908b80176e408ba2e85ba4b7047822b7b59ad52abcae44542fe1",
    CUDA / "kernels/k06_experts.cu": "e2ccc70b6a6b965ce194929aeb2c7be148e8a5dd213c714c2dd3d16c6d5e2d58",
    CUDA / "include/sparkplug_s2.h": "f1360be8abd51c2419ee7e99c963ae4df7295b6372881622b9fbcb485415fad7",
}
# The emulator's opt-in parts that the two files need, and the normalization of the K06 line test.
NEEDS = {
    "emu/cuda_builtins.h": "SPARKPLUG_EMU_ATOMIC_ADD_U32",
    "emu/cuda_emu.h": "SPARKPLUG_EMU_SHFL_SYNC",
    "emu/launch_ex.h": "cudaLaunchKernelEx",
    "tests/k06_line/reference.h": "reference_norm",
}
# h and y of the case that depends neither on the host's tanhf nor on the order of a tensor sum
FROZEN = "95a6a4c2cf6bccac2a87d718f3506501964e976c63eb5c6b5ddfc3fcdc02c6b6"
CASES = "empty", "closed", "chunks", "wrap"
FLAGS = ("-std=c++17 -O2 -Wall -Wno-unused-variable -Wno-unknown-pragmas -Wno-attributes -Wno-maybe-uninitialized -fno-strict-aliasing "
         "-U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off").split()
STOPS = {"unwaited": "a thread ends with a cp.async it never waited for", "stall": "a wait that nothing ends", "ptx": "an instruction the emulator does not have"}

# Each fault: the text, its replacement, and for each case what must show first: a wrong output, a stop of STOPS, "signal"
# for another death, or None if the case passes. `empty` has no chunk. `closed` has one route or ten a chunk and cannot
# see a rounding or an order of additions. Only `chunks` and `wrap` have a second chunk of an expert or a route past 48,
# only `wrap` a second tenant of a place.
ANY, MANY, WRAP = (lambda x: (None, x, x, x)), (lambda x: (None, None, x, x)), (lambda x: (None, None, None, x))
FAULTS = {
    "an expert the call does not state taken": ("if (c.expert >= p.n_experts) c.expert = c.n_ent = 0u;", "", WRAP("h")),
    "more groups than there can be taken": ("min((uint32_t)max(p.g_size[0], 0), p.maxg)", "(uint32_t)max(p.g_size[0], 0)", (None, None, "signal", None)),
    "scale and sum not fused": ("tot[b][0] = fmaf(sl, v[0], tot[b][0]);", "tot[b][0] += sl * v[0];", MANY("h")),
    "tensor chain in reverse": ("for (uint32_t j = 0; j < 4u; j++) {\n            const unsigned long long x", "for (uint32_t j = 4u; j-- > 0u;) {\n            const unsigned long long x", MANY("h")),
    "scale of another row": ("ss[(r_lo + 8u) * 4u + g]", "ss[r_lo * 4u + g]", ANY("h")),
    "last batch of a chunk lost": ("batches = (c.n_ent + 7u) / 8u;\n\n", "batches = c.n_ent / 8u;\n\n", ANY("h")),
    "second round of the epilogue lost": ("rd * kRound < batches * 8u", "rd < 1u", MANY("h")),
    "second chunk of an expert from its start": (" + (ch - pre[2u * g]) * kChunk", "", MANY("h")),
    "a chunk on a group's border in the group before": ("if (pre[2u * mid] <= ch)", "if (pre[2u * mid] < ch)", ANY("h")),
    "a place too few in the ring": ("place = ch % kRing,", "place = ch % (kRing - 1u),", WRAP("h")),
    "a slot past the window taken": ("ok = t < p.rows && s < p.top_k;", "ok = t < p.rows;", WRAP("signal")),
    "rotation with one sign a pair": ("(2u * lane + 1u)) & 1ull", "(2u * lane)) & 1ull", ANY("h")),
    "W2 reads h by token": ("(STAGE == 1 ? t : r) * (K / 2u)", "t * (K / 2u)", ANY("y")),
    "weight from the chunk's start": ("p.g_weight[c.ent0 + m]", "p.g_weight[m]", ANY("y")),
    "the last steps of W2 lost": ("(chunks + kLag) * kStep", "chunks * kStep", ANY("y")),
    "slots not marked": ("= kAbsent;", "= 0u;", ("y",) * 4),
    "every mark item the first": ("i = item * kThreads + tid", "i = tid", ("y",) * 4),
    "no reduction": ("return spk_expert_reduce_launch(rt, a, kLat);", "return SPK_OK;", ("y",) * 4),
    "copies not waited for": ("cp_wait<0>();\n", "", ANY("unwaited")),
    "no barrier behind the copies": ("cp_wait<0>();\n    __syncthreads();", "cp_wait<0>();", ANY("h")),
    "no barrier at a window's end": ("    }\n    __syncthreads();\n  }\n}\n\n/* The epilogue", "    }\n  }\n}\n\n/* The epilogue", ANY("h")),
    "no barrier in the epilogue": ("    __syncthreads();\n    const uint32_t line", "    const uint32_t line", ANY("h")),
    "W1 not counted": ("announce(&p.st->full[place]);", "", ANY("stall")),
    "W2 not counted": ("announce(&p.st->free[place]);", "", WRAP("stall")),
    "W1 waits for its own readers": ("kItems2 * lap,", "kItems2 * (lap + 1u),", ANY("stall")),
    "the queue not reset": ("for (uint32_t i = 0; i < sizeof(RingState)", "for (uint32_t i = 1; i < sizeof(RingState)", ("state",) * 4),
    "another copy instruction": ("cp.async.cg.shared.global.L2::cache_hint", "cp.async.ca.shared.global.L2::cache_hint", ANY("ptx")),
}


def invalid(why):
    print(f"INVALID_CASE: {why}")
    sys.exit(2)


def compiled(out, sparkplug, source, *extra):
    cuda = sparkplug / CUDA
    includes = [ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include", *(cuda / x for x in ("kernels", "shim", "include"))]
    subprocess.run(["g++", *FLAGS, *extra, *(f"-I{x}" for x in includes), f'-DK06_SOURCE="{sparkplug / CUDA / "kernels/k06_experts.cu"}"', "-c", source, "-o", out],
                   check=True, timeout=120)
    return out


def execute(program, *mode):
    return subprocess.run([program, *mode], capture_output=True, timeout=300)


def verdict(case, run):
    """What shows first in a case, or None if it passes."""
    for name, message in STOPS.items():
        if run.returncode == -signal.SIGABRT and message in run.stderr.decode():
            return name
    if run.returncode < 0:
        return "signal"
    found = re.match(rf"{case}: (?:call \d )?(\w+)", run.stdout.decode())
    return None if found and found[1] == "MATCH" and not run.returncode else found[1] if found else "no result"


def main():
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["--falsify"]):
        sys.exit(__doc__)
    sparkplug = Path(sys.argv[1]).resolve()
    for path, digest in PINNED.items():
        if not (sparkplug / path).is_file() or hashlib.sha256((sparkplug / path).read_bytes()).hexdigest() != digest:
            invalid(f"{path} is not the pinned one")
    if subprocess.run(["sha256sum", "--strict", "--quiet", "-c", ROOT / "adapters/sparkplug/source.sha256"], cwd=sparkplug).returncode:
        invalid("a header is not the pinned one")
    for path, name in NEEDS.items():
        if not (ROOT / path).exists() or name not in (ROOT / path).read_text():
            invalid(f"{path} has no {name}")
    text = (sparkplug / KERNEL).read_text()

    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(6) as pool:
        folder = Path(directory)
        sources = HERE / "check.cpp", HERE / "reference.cpp", ROOT / "tests/k06_line/reference.cpp", ROOT / "adapters/sparkplug/runtime.cpp", ROOT / "emu/cuda_emu.cpp"
        common = [pool.submit(compiled, folder / f"{i}.o", sparkplug, source) for i, source in enumerate(sources)]

        def program(name, kernel, *extra):
            ring = compiled(folder / f"{name}.o", sparkplug, HERE / "ring.cpp", f'-DK07_SOURCE="{kernel}"', *extra)
            subprocess.run(["g++", *(x.result() for x in common), ring, "-o", folder / name], check=True, timeout=120)
            return folder / name

        ring, raw = program("ring", sparkplug / KERNEL), program("raw", sparkplug / KERNEL, "-DK07_RAW_PTX")
        jobs = {mode: pool.submit(execute, ring, mode) for mode in (*CASES, "refusals", "no_ring")}
        jobs["expected"] = pool.submit(execute, ring, "closed", "expected")
        jobs["raw PTX"] = pool.submit(execute, raw, "closed")
        done = {mode: job.result() for mode, job in jobs.items()}
        failed = []
        for mode in (*CASES, "refusals", "expected"):
            print(done[mode].stdout.decode() if mode != "expected" else "", end="")
            if done[mode].returncode:
                print(f"{mode}: exit {done[mode].returncode} {done[mode].stderr.decode()}")
                failed.append(mode)
        if hashlib.sha256(done["expected"].stdout).hexdigest() != FROZEN:
            failed.append("frozen digest")
        if "closed: open: 0 tanhf, 0 tensor sums," not in done["closed"].stdout.decode():
            failed.append("closed is no longer closed")
        for mode, message in (("raw PTX", STOPS["ptx"]), ("no_ring", "a kernel of k06_experts.cu other than the reduction")):
            stopped = done[mode].returncode == -signal.SIGABRT and message in done[mode].stderr.decode()
            print(f"{mode}: " + ("stopped, as it must" if stopped else "NOT stopped as expected"))
            failed += [] if stopped else [mode]
        if failed:
            print("FAIL: " + ", ".join(failed))
            return 1
        if len(sys.argv) == 2:
            return 0

        def fault(item):
            i, (old, new, _) = item
            if text.count(old) != 1:
                return f"the text is there {text.count(old)} times", None
            source = folder / f"fault{i}.cu"
            source.write_text(text.replace(old, new))
            broken = program(f"fault{i}", source)
            runs = {case: execute(broken, case) for case in CASES}
            lines = [(run.stdout.decode().split("\n")[0] or f"{case}: exit {run.returncode} {run.stderr.decode().strip()}") for case, run in runs.items()]
            return "; ".join(lines), tuple(verdict(case, run) for case, run in runs.items())

        missed = 0
        for (name, (*_, want)), (output, got) in zip(FAULTS.items(), pool.map(fault, enumerate(FAULTS.values()))):
            missed += got != want
            print(f"{'caught' if got == want else 'FALSIFIER_MISSED'}: {name}: {output}", flush=True)
        print(f"{len(FAULTS) - missed} of {len(FAULTS)} faults caught where they must show")
        return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
