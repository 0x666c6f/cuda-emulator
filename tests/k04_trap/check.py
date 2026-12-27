# SPDX-License-Identifier: Apache-2.0
"""Sparkplug's unchanged K04 FP8 path stops at the `__trap` of its E4M3 conversion, before a code or an output is written.

    python3 -IB tests/k04_trap/check.py SPARKPLUG_GIT_REPOSITORY"""

import hashlib
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

COMMIT = "daa208b9142bcdd594e85aae89a371ba24d63e94"
CRATE = "crates/sparkplug-cuda"
ROOT = Path(__file__).resolve().parents[2]
FLAGS = "-std=c++17 -O0 -g -no-pie -Wno-attributes -fno-strict-aliasing -fno-extern-tls-init -ffp-contract=off -ftrivial-auto-var-init=zero".split()
TRAP = [("fp8.cuh", 223), ("k04_fp8.cu", 81)]  # `__trap()` in pack_e4m3, called by k_fp8_quant
COPY = ("common.cuh", 165)  # the next thing the emulator does not have: cp.async with a byte count, in k_fp8_gemm
STOP = r"cuda_emu: {} \(block 0\.0\.0, thread (\d+), warp \d+, lane \d+\)\n"
TRAPPED, NO_PTX = STOP.format("the kernel called __trap"), STOP.format("an instruction the emulator does not have")
N = 1024
CALLS = [("MXFP8", 1, 64), ("MXFP8", 13, 1024), ("INT4", 1, 64), ("INT4", 13, 1024)]  # weights, rows, k
SEEDS = range(1, 17)
SCALE = 118  # of a row of BF16 0x3F3F, 1.49 * 2^-1: the largest E4M3 is 1.75 * 2^8, so 2^(s - 127) = 2^-9
# Every Sparkplug file that the compiler reads for the unit of k04_fp8.cu, and those that its launcher adds.
DIRECT = {
    f"{CRATE}/include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    f"{CRATE}/kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    f"{CRATE}/kernels/fp8.cuh": "d5ae07cabb52604fea31370b0d279ffa985028f9a2599ec0121cd69588bf1f3a",
    f"{CRATE}/kernels/k03_linear.cuh": "b3883b421774d56895ffa6b07f4bae4e98afae70841450fc930a4cc00bf009ef",
    f"{CRATE}/kernels/k04_fp8.cu": "30690a65307768351c9e35cd87c04ce84f6033ff9facd66b32eb57f8a376ff42",
    f"{CRATE}/kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    f"{CRATE}/shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
}
LAUNCHER = {
    f"{CRATE}/kernels/k03_batch.cu": "2f9f5f246f4ab7199482deaafdde73b78de466f807af6cd4b61f7ededa10ebf1",
    f"{CRATE}/kernels/k03_linear.cu": "7e4b3d789f3a46974a450074d8395391819084ea055fbc9a60ef8f87f5bc5fe6",
}
FALL = '#define __trap() ((void)0)\n#include "k04_fp8.cu"\n'  # the control, a source file behind the adapter


class Wrong(Exception):
    pass


def need(ok, what):
    if not ok:
        raise Wrong(what)


def run(*command):
    return subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=300)


def tool(*command):
    r = run(*command)
    if r.returncode:
        sys.exit(f"FAIL {command[0]}: exit {r.returncode}\n{r.stderr}")
    return r.stdout


def closure(depfiles, consumer, pinned):
    """The files behind these units are the pinned Sparkplug sources, files of this repository and system headers."""
    seen = set()
    for depfile in depfiles:
        for name in depfile.read_text().replace("\\\n", " ").split(":", 1)[1].split():
            path = Path(name).resolve()
            if path.is_relative_to(consumer):
                seen.add(str(path.relative_to(consumer)))
            else:
                need(any(path.is_relative_to(p) for p in (ROOT / "emu", ROOT / "adapters/sparkplug", ROOT / "tests", "/usr/include", "/usr/lib/gcc")),
                     f"a dependency from elsewhere: {path}")
    need(seen == set(pinned), f"other Sparkplug files than the pinned ones: {sorted(seen ^ set(pinned))}")
    for name, digest in pinned.items():
        need(hashlib.sha256((consumer / name).read_bytes()).hexdigest() == digest, f"not the pinned bytes: {name}")


def call(exe, weights, rows, k, seed):
    """How the process ended, its message, what it had written, and the kernel and Sparkplug lines on its stack, innermost first."""
    r = run(exe, weights, rows, k, seed)
    first, *stack = r.stdout.splitlines() or [""]
    end = re.fullmatch(r"(?:aborted|returned) inputs (\d+) codes (\d+) y (\d+) tails((?: \d+:\d+:\d+)*)", first)
    need(end, f"no report: exit {r.returncode} {r.stdout}{r.stderr}")
    written = dict(zip(("inputs", "codes", "y"), map(int, end.groups()[:3])), tails=[tuple(map(int, t.split(":"))) for t in end[4].split()])
    frames = tool("addr2line", "-Cfi", "-e", exe, *(hex(int(a, 16) - 1) for a in stack)) if stack else ""
    kernel = re.search(r"\bk_\w+", frames)
    return r.returncode, r.stderr, written, kernel and kernel[0], [(f, int(n)) for f, n in re.findall(rf"/{CRATE}/\S*?([^/\s]+):(\d+)", frames)]


def closed(result):
    """The claim of this test about one call. Returns the thread that stopped."""
    code, message, written, kernel, lines = result
    need(code == -signal.SIGABRT, f"the launcher went on to the end: exit {code}, {written}")
    at = re.fullmatch(TRAPPED, message)
    need(at, f"another message, at {lines[:1]}, {written['codes']} bytes of codes: {message.strip()}")
    need(kernel == "k_fp8_quant" and lines[:2] == TRAP, f"stopped in {kernel} at {lines[:2]}, not at {TRAP}")
    need(not (written["inputs"] or written["codes"] or written["y"]), f"written before the stop: {written}")
    # k04_fp8.cu:78 stores the row's scale before it converts: threads 0 to 3 a word each. The first thread to convert stops.
    thread = int(at[1])
    need(written["tails"] == ([(0, thread, 0 if thread else SCALE)] if thread < 4 else []), f"thread {thread} stopped, and the scales are {written['tails']}")
    return thread


def main(repo):
    with tempfile.TemporaryDirectory(prefix="k04-trap-") as temp:
        out = Path(temp).resolve()
        consumer = out / "sparkplug"
        tree = tool("git", "--no-replace-objects", "-C", repo, "ls-tree", "-r", "--name-only", COMMIT, "--", *(f"{CRATE}/{d}" for d in ("kernels", "include", "shim")))
        for name in tree.splitlines():
            (consumer / name).parent.mkdir(parents=True, exist_ok=True)
            blob = subprocess.run(["git", "--no-replace-objects", "-C", repo, "cat-file", "blob", f"{COMMIT}:{name}"], capture_output=True, check=True, timeout=30)
            (consumer / name).write_bytes(blob.stdout)
        crate = consumer / CRATE
        paths = (ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include", crate / "kernels", crate / "include", crate / "shim")
        kernel = ROOT / "tests/k03_primitives/kernel.cpp"

        def compile(name, source, *defines):
            tool("g++", *FLAGS, *(f"-I{p}" for p in paths), *defines, "-MD", "-MF", out / f"{name}.d", "-c", source, "-o", out / f"{name}.o")
            return out / f"{name}.o"

        rest = [compile("linear", kernel, '-DSOURCE="k03_linear.cu"', "-DREGION=linear_region"),
                compile("batch", kernel, "-DBATCH", '-DSOURCE="k03_batch.cu"', "-DREGION=batch_region"), compile("stop", ROOT / "tests/k04_trap/stop.cpp"),
                compile("runtime", ROOT / "adapters/sparkplug/runtime.cpp"), compile("emu", ROOT / "emu/cuda_emu.cpp")]

        def program(name, source):
            tool("g++", "-no-pie", "-Wl,--no-undefined", compile(f"{name}_fp8", kernel, "-DFP8", f'-DSOURCE="{source}"', "-DREGION=fp8_region"), *rest, "-o", out / name)
            return out / name

        exe = program("unchanged", "k04_fp8.cu")
        unit = [out / "unchanged_fp8.d"]
        closure(unit, consumer, DIRECT)
        closure(unit + [o.with_suffix(".d") for o in rest], consumer, DIRECT | LAUNCHER)
        print(f"ok Sparkplug {COMMIT[:8]}: {len(DIRECT)} files behind k04_fp8.cu, {len(DIRECT | LAUNCHER)} with its launcher", flush=True)

        header = crate / "kernels/fp8.cuh"
        pinned = header.read_bytes()
        header.write_bytes(pinned + b"\n")
        try:
            closure(unit, consumer, DIRECT)
        except Wrong as wrong:
            need(str(wrong) == f"not the pinned bytes: {CRATE}/kernels/fp8.cuh", str(wrong))
        else:
            raise Wrong("the closure accepts a changed fp8.cuh")
        header.write_bytes(pinned)
        print("ok the closure refuses a changed fp8.cuh", flush=True)

        early = 0
        for weights, rows, k in CALLS:
            threads = [closed(call(exe, weights, rows, k, seed)) for seed in SEEDS]
            early += sum(t < 4 for t in threads)
            print(f"ok {weights} {N} x {k}, rows {rows}: fp8.cuh:223 in k_fp8_quant, threads {threads}, no code and no output written", flush=True)
        need(0 < early < len(CALLS) * len(SEEDS), "the lane orders do not show both cases of the scale")
        print(f"ok the scale's word of the stopping thread, and no other, was there in {early} of {len(CALLS) * len(SEEDS)} stops", flush=True)

        (out / "fall.inc").write_text(FALL)
        weights, rows, k = CALLS[1]
        fell = call(program("fall", out / "fall.inc"), weights, rows, k, SEEDS[0])
        code, message, written, kernel_, lines = fell
        # SIGABRT and an untouched output, as in the real stop, but the operands are complete: every code is 0
        need(code == -signal.SIGABRT and re.fullmatch(NO_PTX, message) and kernel_ == "k_fp8_gemm" and lines[0] == COPY and not written["y"]
             and written["codes"] == rows * k and len(written["tails"]) == rows * 4, f"the control did something else: {fell}")
        try:
            closed(fell)
        except Wrong as wrong:
            print(f"ok refused when __trap falls through: {wrong}", flush=True)
        else:
            raise Wrong("__trap falls through, and the check does not see it")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: check.py SPARKPLUG_GIT_REPOSITORY")
    try:
        main(Path(sys.argv[1]).resolve(strict=True))
    except Wrong as wrong:
        sys.exit(f"FAIL {wrong}")
