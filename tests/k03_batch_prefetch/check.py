# SPDX-License-Identifier: Apache-2.0
"""Sparkplug's unchanged integer K03 batch kernel stops at its own L2 prefetch, before it writes anything.

    python3 -IB tests/k03_batch_prefetch/check.py SPARKPLUG_GIT_REPOSITORY"""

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
SITE = ("k03_batch.cu", 117)  # asm volatile("prefetch.global.L2 [%0];" ...) in the lambda `ahead`
MMA = ("k03_batch.cu", 51)  # the next instruction the emulator does not have: the s8 mma
STOP = r"cuda_emu: an instruction the emulator does not have \(block 0\.0\.0, thread \d+, warp \d+, lane (\d+)\)\n"
# rows, n, k and the lanes that prefetch, `kLines` in the source: one call for each k_linear_u4_batch<NS, W> of the launcher
CALLS = {"<2, 24>": (4, 64, 6144, 10), "<3, 24>": (6, 128, 512, 10), "<4, 24>": (8, 128, 512, 10), "<6, 16>": (9, 128, 512, 10),
         "<8, 16>": (16, 128, 512, 19), "<12, 16>": (24, 128, 512, 10), "<16, 8>": (32, 128, 512, 10)}
SEEDS = (0x9E3779B97F4A7C15, 1, 2, 3)
# Every Sparkplug file that the compiler reads for this program.
SOURCES = {
    f"{CRATE}/include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    f"{CRATE}/kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    f"{CRATE}/kernels/fp8.cuh": "d5ae07cabb52604fea31370b0d279ffa985028f9a2599ec0121cd69588bf1f3a",
    f"{CRATE}/kernels/k03_batch.cu": "2f9f5f246f4ab7199482deaafdde73b78de466f807af6cd4b61f7ededa10ebf1",
    f"{CRATE}/kernels/k03_linear.cu": "7e4b3d789f3a46974a450074d8395391819084ea055fbc9a60ef8f87f5bc5fe6",
    f"{CRATE}/kernels/k03_linear.cuh": "b3883b421774d56895ffa6b07f4bae4e98afae70841450fc930a4cc00bf009ef",
    f"{CRATE}/kernels/k04_fp8.cu": "30690a65307768351c9e35cd87c04ce84f6033ff9facd66b32eb57f8a376ff42",
    f"{CRATE}/kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    f"{CRATE}/shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
}
# Replacements of emu/ptx_traps.h for the controls, put between the adapter and the unchanged kernel file.
FALLS = {
    "the prefetch falls through": '(__builtin_strstr(#__VA_ARGS__, "prefetch.global.L2") ? (void)0 : emu::no_instruction(), 0)',
    "all inline PTX falls through": "0",
}


class Wrong(Exception):
    pass


def need(ok, what):
    if not ok:
        raise Wrong(what)


def run(*command, timeout=300):
    return subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=timeout)


def tool(*command):
    r = run(*command)
    if r.returncode:
        sys.exit(f"FAIL {command[0]}: exit {r.returncode}\n{r.stderr}")
    return r.stdout


def closure(depfiles, consumer):
    """The files behind the program are the pinned Sparkplug sources, files of this repository and system headers."""
    seen = set()
    for depfile in depfiles:
        for name in depfile.read_text().replace("\\\n", " ").split(":", 1)[1].split():
            path = Path(name).resolve()
            if path.is_relative_to(consumer):
                seen.add(str(path.relative_to(consumer)))
            else:
                need(any(path.is_relative_to(p) for p in (ROOT / "emu", ROOT / "adapters/sparkplug", ROOT / "tests", "/usr/include", "/usr/lib/gcc")),
                     f"a dependency from elsewhere: {path}")
    need(seen == set(SOURCES), f"other Sparkplug files than the pinned ones: {sorted(seen ^ set(SOURCES))}")
    for name, digest in SOURCES.items():
        need(hashlib.sha256((consumer / name).read_bytes()).hexdigest() == digest, f"not the pinned bytes: {name}")


def call(exe, rows, n, k, seed):
    """How the process ended, its message, what it had written, the innermost line of a Sparkplug file on its stack, and the kernel."""
    r = run(exe, rows, n, k, seed)
    first, *stack = r.stdout.splitlines() or [""]
    end = re.fullmatch(r"(aborted|returned) inputs (\d+) shared (\d+) parts (\d+) y (\d+)", first)
    need(end, f"no report: exit {r.returncode} {r.stdout}{r.stderr}")
    site = kernel = None
    if stack:
        frames = tool("addr2line", "-Cfi", "-e", exe, *(hex(int(a, 16) - 1) for a in stack))
        site = re.search(rf"/{CRATE}/\S*?([^/\s]+):(\d+)", frames)
        site = site and (site[1], int(site[2]))
        kernel = re.search(r"k_linear_u4_batch(<\d+, \d+>)", frames)
        kernel = kernel and kernel[1]
    return r.returncode, r.stderr, dict(zip(("inputs", "shared", "parts", "y"), map(int, end.groups()[1:]))), site, kernel


def closed(result, name, lanes):
    """The claim of this test about one call."""
    code, message, written, site, kernel = result
    need(code == -signal.SIGABRT, f"the kernel went on to the end: exit {code}, {written}")
    at = re.fullmatch(STOP, message)
    need(at, f"another message: {message}")
    need(site == SITE, f"stopped at {site}, not at {SITE}: {written}")
    need(kernel == name, f"in {kernel}, not in {name}")
    need(int(at[1]) < lanes, f"lane {at[1]} has no prefetch")
    need(not any(written.values()), f"written before the stop: {written}")
    return int(at[1])


def main(repo):
    with tempfile.TemporaryDirectory(prefix="k03-prefetch-") as temp:
        out = Path(temp).resolve()
        consumer = out / "sparkplug"
        consumer.mkdir()
        tree = tool("git", "--no-replace-objects", "-C", repo, "ls-tree", "-r", "--name-only", COMMIT, "--", *(f"{CRATE}/{d}" for d in ("kernels", "include", "shim")))
        for name in tree.splitlines():
            (consumer / name).parent.mkdir(parents=True, exist_ok=True)
            blob = subprocess.run(["git", "--no-replace-objects", "-C", repo, "cat-file", "blob", f"{COMMIT}:{name}"], capture_output=True, check=True, timeout=30)
            (consumer / name).write_bytes(blob.stdout)
        crate = consumer / CRATE
        paths = (ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include", crate / "kernels", crate / "include", crate / "shim")
        include = [f"-I{p}" for p in paths]
        kernel = ROOT / "tests/k03_primitives/kernel.cpp"

        def compile(name, source, *defines):
            tool("g++", *FLAGS, *include, *defines, "-MD", "-MF", out / f"{name}.d", "-c", source, "-o", out / f"{name}.o")
            return out / f"{name}.o"

        rest = [compile("linear", kernel, '-DSOURCE="k03_linear.cu"', "-DREGION=linear_region"),
                compile("fp8", kernel, "-DFP8", '-DSOURCE="k04_fp8.cu"', "-DREGION=fp8_region"), compile("stop", ROOT / "tests/k03_batch_prefetch/stop.cpp"),
                compile("runtime", ROOT / "adapters/sparkplug/runtime.cpp"), compile("emu", ROOT / "emu/cuda_emu.cpp")]

        def program(name, source):
            exe = out / name
            tool("g++", "-no-pie", "-Wl,--no-undefined", compile(f"{name}_batch", kernel, "-DBATCH", f'-DSOURCE="{source}"', "-DREGION=batch_region"), *rest, "-o", exe)
            return exe

        exe = program("unchanged", "k03_batch.cu")
        depfiles = [out / f"{n}.d" for n in ("unchanged_batch", "linear", "fp8", "stop", "runtime", "emu")]
        closure(depfiles, consumer)
        text = (crate / "kernels/k03_batch.cu").read_text()
        lines = text.splitlines()
        need("prefetch.global.L2" in lines[SITE[1] - 1] and text.count("prefetch.global.L2") == 1, "the prefetch is elsewhere")
        print(f"ok {len(SOURCES)} Sparkplug files at {COMMIT[:8]} are the whole closure", flush=True)

        changed = crate / "kernels/k03_batch.cu"
        pinned = changed.read_bytes()
        changed.write_bytes(pinned + b"\n")
        try:
            closure(depfiles, consumer)
        except Wrong as wrong:
            need(str(wrong) == f"not the pinned bytes: {CRATE}/kernels/k03_batch.cu", str(wrong))
        else:
            raise Wrong("the closure accepts a changed kernel file")
        changed.write_bytes(pinned)
        print("ok the closure refuses a changed kernel file", flush=True)

        for name, (rows, n, k, lanes) in CALLS.items():
            at = [closed(call(exe, rows, n, k, seed), name, lanes) for seed in SEEDS]
            print(f"ok k_linear_u4_batch{name}, {rows} rows, {n} x {k}: {SITE[0]}:{SITE[1]}, lanes {at}, nothing written", flush=True)

        for i, (what, operand) in enumerate(FALLS.items()):
            (out / f"fall{i}.inc").write_text(f'#undef volatile\n#define volatile(...) ("" : : "r"({operand}))\n#include "k03_batch.cu"\n')
            fell = call(program(f"fall{i}", out / f"fall{i}.inc"), *CALLS["<6, 16>"][:3], SEEDS[0])
            code, message, written, site, _ = fell
            if i == 0:  # the same message and exit as the real stop: only the place and the shared memory tell them apart
                need(code == -signal.SIGABRT and re.fullmatch(STOP, message) and site == MMA and written["shared"] and not written["parts"] and not written["y"],
                     f"{what}: {fell}")
            else:
                need(code == 0 and not message and written["parts"] and written["y"], f"{what}: {fell}")
            try:
                closed(fell, "<6, 16>", CALLS["<6, 16>"][3])
            except Wrong as wrong:
                print(f"ok refused when {what}: {wrong}", flush=True)
            else:
                raise Wrong(f"{what}, and the check does not see it")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: check.py SPARKPLUG_GIT_REPOSITORY")
    try:
        main(Path(sys.argv[1]).resolve(strict=True))
    except Wrong as wrong:
        sys.exit(f"FAIL {wrong}")
