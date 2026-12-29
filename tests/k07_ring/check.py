# SPDX-License-Identifier: Apache-2.0
"""The engine's ring kernel, k07_ring.cu, with one block at a time and with several side by side: the same words, and three faults in its waits.

    python3 -IB tests/k07_ring/check.py SPARKPLUG [JOBS]

SPARKPLUG is a checkout of the engine. The kernel is read from there and is not in this repository. Its text is taken as it is but for the one inline PTX
statement, a cp.async of 16 bytes with a cache hint, which becomes the same copy without the hint."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import os
import re
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = "-std=c++17 -O3 -Wall -Wno-unused -Wno-unknown-pragmas -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -pthread".split()

KERNELS = "crates/sparkplug-cuda/kernels"
PTX = '  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src), "l"(spk_l2_policy_evict_first()));\n'
FROM = {"common.cuh": ("f16_to_f32", "f32_to_f16", "clamped_relu2_f32"), "k06_experts.cuh": ("w25_pair", "w25_fragment")}


def function(text, name):
    m = re.search(rf"(?m)^__device__ __forceinline__ [\w ]+\b{name}\(.*?(?:\}}\n(?=\n|/|_)|^\}}\n)", text, re.S)
    if not m or "asm" in m[0]:
        sys.exit(f"FAIL {name}: not found without inline PTX")
    return m[0]


def ring(root, fault=None):
    kernels = Path(root) / KERNELS
    text = (kernels / "k07_ring.cu").read_text()
    if text.count(PTX) != 1 or text.count("asm") != 1:
        sys.exit("FAIL k07_ring.cu has other inline PTX than the one copy")
    begin, end = text.index("#ifndef SPK_K07_RING"), text.index("\n}  // namespace\n")
    kernel = text[begin:end].replace(PTX, "  emu::copy_async(dst, src, 16);\n") + "\n}  // namespace\n"
    if fault:
        if kernel.count(fault[0]) != 1:
            sys.exit(f"FAIL k07_ring.cu has not one place for {fault[0]}")
        kernel = kernel.replace(*fault)
    absent = re.search(r"(?m)^constexpr uint32_t kAbsent = .*\n", (kernels / "k06_experts.cuh").read_text())[0]
    helpers = "".join(function((kernels / f).read_text(), n) for f, names in FROM.items() for n in names)
    return '#include "host.h"\n' + helpers + absent + kernel


FULL, FREE = "await(&p.st->full[place], kItems1 * (lap + 1u), seen)", "await(&p.st->free[place], kItems2 * lap, seen)"
COPIES = {
    "the kernel": None,
    "a reader that waits for one writer less": (FULL, FULL.replace("(lap + 1u)", "(lap + 1u) - 1u")),
    "a writer that waits for one reader less": (FREE, FREE.replace("kItems2 * lap", "(lap ? kItems2 * lap - 1u : 0u)")),
    "a first lap that waits for readers to come": (FREE, FREE.replace("lap", "(lap + 1u)")),
}
# Blocks at once: at one of how many barriers a block falls behind, and for how many turns. An item takes some 400 turns, and the others have to take about 50 items
# before one needs what the block behind has not done. So with few blocks a pause is long.
PAUSES = {2: (1500, 60000), 5: (800, 30000), 48: (400, 3000)}
ORDERS = ("ascending", "descending", "seeded:7")
LIMIT = "no block of the launch ended within the limit of turns"


def need(ok, what, detail=""):
    if not ok:
        sys.exit(f"FAIL {what}\n{detail}")
    print("ok", what, flush=True)


def main():
    root, jobs = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else min(12, os.cpu_count())
    print("k07_ring.cu", hashlib.sha256((root / KERNELS / "k07_ring.cu").read_bytes()).hexdigest(), flush=True)
    with tempfile.TemporaryDirectory(prefix="k07-ring-") as temp, ThreadPoolExecutor(jobs) as pool:
        work = Path(temp)

        def built(i, fault):
            folder = work / str(i)
            folder.mkdir()
            (folder / "ring.h").write_text(ring(root, fault))
            r = subprocess.run(["g++", *FLAGS, "-I", folder, "-I", HERE, "-I", ROOT / "emu", "-I", ROOT / "emu/include", HERE / "launch.cpp",
                                ROOT / "emu/cuda_emu.cpp", "-o", folder / "launch"], capture_output=True, text=True, timeout=300)
            if r.returncode or r.stderr:
                sys.exit(f"FAIL {list(COPIES)[i]} does not build\n{r.stderr}")
            return folder / "launch"

        programs = dict(zip(COPIES, pool.map(built, range(len(COPIES)), COPIES.values())))

        def run(copy, together, order="ascending", seed=1, pauses=(0, 0), limit=100000000):
            env = {**os.environ, "CUDA_EMU_BLOCK_ORDER": order, "CUDA_EMU_WARP_ORDER": "legacy"}
            r = subprocess.run([str(c) for c in (programs[copy], together, limit, seed, *pauses)], env=env, capture_output=True, text=True, timeout=600)
            words, _, barriers = r.stdout.strip().rpartition(" barriers ")
            return r, words, int(barriers or 0)

        whole, weak, late, cycle = COPIES
        # The slow ones first, so that all end at about the same time.
        side = {(n, order): pool.submit(run, whole, n, order, 1 + i, PAUSES[n]) for n in (48, 5, 2) for i, order in enumerate(ORDERS)}
        broken = {(copy, seed): pool.submit(run, copy, 48, "ascending", seed, PAUSES[48]) for copy in (weak, late) for seed in (1, 2)}
        alone = {(copy, order): pool.submit(run, copy, 1, order) for copy, order in ((whole, "ascending"), (whole, "descending"), (weak, "ascending"), (late, "ascending"))}
        circles = {n: pool.submit(run, cycle, n, "ascending", 1, (0, 0), 20000) for n in (2, 5, 48)}

        r, want, least = alone[whole, "ascending"].result()
        need(r.returncode == 0 and re.fullmatch(r"y [0-9a-f]{16} absent \d+ bad 0 guards 0 state 0 routes \d+ chunks (\d+)", want) and int(want.split()[-1]) > 48,
             f"one block at a time: {want}", r.stdout + r.stderr)
        for (n, order), job in side.items():
            r, words, barriers = job.result()
            need(r.returncode == 0 and words == want and barriers > least and (barriers - least) % 2 == 0,
                 f"{n} blocks side by side, {order}: the same words, {(barriers - least) // 2} waits looked again", r.stdout + r.stderr)
        for (copy, order), job in alone.items():
            r, words, barriers = job.result()
            need(r.returncode == 0 and (words, barriers) == (want, least), f"{copy}, one block at a time, {order}: the same words, and no wait looked again", r.stdout + r.stderr)
        for (copy, seed), job in broken.items():
            r, words, _ = job.result()
            need(r.returncode == 0 and words.startswith("y ") and words != want and words.split()[2:] == want.split()[2:],
                 f"{copy}, 48 blocks side by side, seed {seed}: other words", r.stdout + r.stderr)
        for n, job in circles.items():
            r = job.result()[0]
            need(r.returncode == -signal.SIGABRT and not r.stdout and r.stderr.startswith(f"cuda_emu: {LIMIT}"), f"{cycle}, {n} blocks side by side: stops at the limit", r.stdout + r.stderr)


if __name__ == "__main__":
    main()
