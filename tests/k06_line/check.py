#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the W25 line kernel of Sparkplug's unchanged k06_experts.cu on the CPU emulator.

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
KERNEL = CUDA / "kernels/k06_experts.cu"
# What adapters/sparkplug/source.sha256 does not pin.
PINNED = {
    KERNEL: "e2ccc70b6a6b965ce194929aeb2c7be148e8a5dd213c714c2dd3d16c6d5e2d58",
    CUDA / "include/sparkplug_s2.h": "f1360be8abd51c2419ee7e99c963ae4df7295b6372881622b9fbcb485415fad7",
}
# The emulator's opt-in parts that the whole file needs.
NEEDS = {
    "emu/cuda_builtins.h": "SPARKPLUG_EMU_ATOMIC_ADD_U32",
    "emu/cuda_emu.h": "SPARKPLUG_EMU_SHFL_SYNC",
    "emu/launch_ex.h": "cudaLaunchKernelEx",
}
# h and y of the five routes of the case that depends neither on the host's tanhf nor on the order of a tensor sum
FROZEN = "36612f8092bcea71201ded3dc2165f762cfce7abb7a89bc32c4b10810f62cd7d"
CASES = "single", "impulse", "window", "edges"
FLAGS = ("-std=c++17 -O2 -Wall -Wno-unused-variable -Wno-unknown-pragmas -Wno-attributes -fno-strict-aliasing -U_FORTIFY_SOURCE "
         "-fno-extern-tls-init -ffp-contract=off").split()

# Each fault: the text, its replacement, and for each case the output that must be wrong first (None: the case passes;
# "signal": the process dies in it). W1 writes h, W2 writes y, the normalization writes out. `single` takes one route an
# item, so it cannot see how routes share one. `impulse` cannot see a rounding or an order of additions.
H, Y = ("h",) * 4, ("y",) * 4
ROUNDING, SHARED = ("h", None, "h", "h"), (None, "h", "h", "h")
FAULTS = {
    "scale and sum fused": ("acc[j][0][0] += v0;\n            acc[j][1][0] += v1;",
                            "acc[j][0][0] = diag ? fmaf(sc[0], (q & 1u) ? c[1] : c[0], acc[j][0][0]) : 0.0f;\n"
                            "            acc[j][1][0] = diag ? fmaf(sc[1], (q & 1u) ? c[3] : c[2], acc[j][1][0]) : 0.0f;", ROUNDING),
    "tensor chain in reverse": ("for (uint32_t u = 0; u < NM; u++) {\n            /* W25: pairs", "for (uint32_t u = NM; u-- > 0u;) {\n            /* W25: pairs", ROUNDING),
    "eight sums closed in index order": ("for (int o = 16; o > 0; o >>= 1) v +=", "for (int o = 1; o < 32; o <<= 1) v +=", ROUNDING),
    "halves of the columns swapped": ("{xj[(W25 ? u : 2u * u) * kw + wr], xj[(W25 ? 4u + u : 2u * u + 1u) * kw + wr]}",
                                      "{xj[(W25 ? 4u + u : 2u * u) * kw + wr], xj[(W25 ? u : 2u * u + 1u) * kw + wr]}", H),
    "lanes off the diagonal taken": ("const bool diag = tq == (q >> 1);", "const bool diag = tq == (q & 3u);", H),
    "one row's scales for both lines": ("ln = li + h * lg", "ln = li", H),
    "scale of another group": ("4u * (ln & 7u) + (q >> 1)", "4u * (ln & 7u) + (q >> 2)", H),
    "a row's end inside a line missed": ("RG > 1u && gq >= G", "false", H),
    "second line of a pair one row down": ("wb[d] = K06_LDW(cl + (fi + lg) * 32u + lane)", "wb[d] = K06_LDW(cl + (fi + 1u) * 32u + lane)", H),
    "its sum in the wrong row": ("rs[j * OUT + warp * RW + row0 + RG] = s1", "rs[j * OUT + warp * RW + row0 + 1u] = s1", H),
    "the fourth route lost": ("(c + EP - 1u) / EP * subs", "c / EP * subs", SHARED),
    "one activation buffer for three routes": ("const uint32_t* xj = xs + j * PW * kw;", "const uint32_t* xj = xs;", SHARED),
    "a slot past the window taken": ("if (t < p.rows && s < p.top_k) live |=", "if (t < p.rows) live |=", (None, None, None, "signal")),
    "an expert that does not exist taken": ("if (j < n_ent && e < p.n_experts)", "if (j < n_ent)", (None, None, None, "signal")),
    "no barrier before the epilogue": ("/* on its way during the epilogue */\n    __syncthreads();", "", H),
    "rotation without its signs": ("(uint32_t)((p.wht_mask >> r) & 1ull) ^ ", "", H),
    "weight of the first route": ("p.g_weight[ent0] * 4.0f;", "p.g_weight[0] * 4.0f;", Y),
    "no mark on slots without a route": ("= kAbsent;\n  }\n  __syncthreads();\n  const uint32_t total = pre[2u * size];\n  const uint32_t q =",
                                         "= 0u;\n  }\n  __syncthreads();\n  const uint32_t total = pre[2u * size];\n  const uint32_t q =", Y),
    "marked slots not filled": ("y[(uint64_t)s * KL + j] = 0.0f;", ";", Y),
    "the other queue not reset": ("if (blockIdx.x == 0u) *p.other = 0u;", "", ("queue",) * 4),
    "a warp left out of the norm": ("for (uint32_t w = 0; w < 8u; w++) ms +=", "for (uint32_t w = 0; w < 7u; w++) ms +=", ("out",) * 4),
}


def invalid(why):
    print(f"INVALID_CASE: {why}")
    sys.exit(2)


def build(out, sparkplug, kernel, *extra):
    cuda = sparkplug / CUDA
    includes = [ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include", *(cuda / x for x in ("kernels", "shim", "include"))]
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
    for path, digest in PINNED.items():
        if hashlib.sha256((sparkplug / path).read_bytes()).hexdigest() != digest:
            invalid(f"{path} is not the pinned one")
    if subprocess.run(["sha256sum", "--strict", "--quiet", "-c", ROOT / "adapters/sparkplug/source.sha256"], cwd=sparkplug).returncode:
        invalid("a header is not the pinned one")
    for path, name in NEEDS.items():
        if not (ROOT / path).exists() or name not in (ROOT / path).read_text():
            invalid(f"{path} has no {name}")
    text = (sparkplug / KERNEL).read_text()

    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(6) as pool:
        folder = Path(directory)
        default = pool.submit(build, folder / "default", sparkplug, sparkplug / KERNEL, "-DK06_DEFAULT_HINT")
        program = build(folder / "k06", sparkplug, sparkplug / KERNEL)
        jobs = {mode: pool.submit(execute, program, mode) for mode in ("open", "expected", "refusals", "one_call", "unregistered", "prefill")}
        jobs["default hint"] = pool.submit(execute, default.result(), "one_call")
        done = {mode: job.result() for mode, job in jobs.items()}
        print(done["open"].stdout.decode() + done["refusals"].stdout.decode(), end="")
        failed = [mode for mode in ("open", "expected", "refusals", "one_call") if done[mode].returncode]
        if hashlib.sha256(done["expected"].stdout).hexdigest() != FROZEN:
            failed.append("frozen digest")
        if "impulse: open: 0 tanhf, 0 tensor sums, 0 scaled sums," not in done["open"].stdout.decode():
            failed.append("impulse is no longer closed")
        ptx = "an instruction the emulator does not have"
        for mode, message in (("unregistered", "an __ldg of what is no weight"), ("default hint", ptx), ("prefill", ptx)):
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
