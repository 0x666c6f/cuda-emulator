# SPDX-License-Identifier: Apache-2.0
"""The integer `mma` of u4 with s4 and of u8 with s8, against a dense product, and every matrix product where no lane runs.

    python3 -IB tests/int_mma/check.py"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import shutil
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = "-std=c++17 -O1 -g -no-pie -fno-crossjumping -fno-optimize-sibling-calls -Wno-attributes -U_FORTIFY_SOURCE -fno-strict-aliasing -fno-extern-tls-init -ffp-contract=off".split()
FAULTS = {  # the text of mma_int.h, and what a dense product then has: B without its sign, no C, C of the other column
    "B unsigned": ("element<BITS, true>(in[4 + half], i)", "element<BITS, false>(in[4 + half], i)"),
    "no C": ("uint32_t sum = lanes[lane]->in[6 + j];", "uint32_t sum = 0;"),
    "C of the other column": ("uint32_t sum = lanes[lane]->in[6 + j];", "uint32_t sum = lanes[lane]->in[6 + (j ^ 1)];"),
}
LOW, HIGH = -(1 << 31), (1 << 31) - 1
EVERY = {"s8s8": "mma_s8 outside a running fiber", "u8s8": "mma_u8s8 outside a running fiber", "u4s4": "mma_u4s4 outside a running fiber",
         **{name: "a warp instruction outside a running lane" for name in ("fp16", "bf16", "e4m3")},
         **{name: "exact mma outside a running lane" for name in ("exact-fp16", "exact-bf16", "exact-bf16-acc")}, "mxfp4": "MXFP4 outside a running lane"}


def need(ok, what):
    if not ok:
        sys.exit(f"FAIL {what}")


def run(*command, **options):
    return subprocess.run([str(c) for c in command], capture_output=True, timeout=300, **options)


def tool(*command):
    r = run(*command, text=True)
    need(r.returncode == 0, f"{command[0]}: exit {r.returncode}\n{r.stderr}")
    return r.stdout


# ---- the instructions: a dense product, scattered into registers by the element numbers of the PTX text ----


def tiles(bits):
    """(A 16 x K unsigned, B K x 8 signed, C 16 x 8): every pair of values, in every k-slot at least once, the extremes, and random ones. C is another number
    in each place, or at an end of s32, so that the sum of the extremes goes past it both ways."""
    place = [[1000 * r + c - 8000 for c in range(8)] for r in range(16)]
    rng, depth, values, half = random.Random(355 + bits), 256 // bits, 1 << bits, 1 << (bits - 1)
    one = [(u, s) for u in range(0, values, 16) for s in range(-half, half, 8)]
    for i in range(max(len(one), depth * len(one) if bits == 4 else 0)):
        (u, s), slot = one[i % len(one)], i // len(one) if bits == 4 else i % depth
        yield ([[u + r if k == slot else 0 for k in range(depth)] for r in range(16)],
               [[s + c if k == slot else 0 for c in range(8)] for k in range(depth)], place)
    for u, s in ((values - 1, -half), (values - 1, half - 1), (0, -half), (half, -1)):
        for c in (0, LOW, HIGH):
            yield [[u] * depth for _ in range(16)], [[s] * 8 for _ in range(depth)], [[c] * 8 for _ in range(16)]
    for _ in range(64):
        yield ([[rng.randrange(values) for _ in range(depth)] for _ in range(16)], [[rng.randrange(-half, half) for _ in range(8)] for _ in range(depth)],
               [[rng.randint(LOW, HIGH) for _ in range(8)] for _ in range(16)])


def scatter(bits, a, b, c):
    """The 32 lanes' a0 to a3, b0, b1, c0 to c3. Element i of a lane's A fragment has row g where i / each is even, else g + 8."""
    each, half, mask, words = 32 // bits, 128 // bits, (1 << bits) - 1, []
    for lane in range(32):
        g, t = divmod(lane, 4)
        for register in range(4):
            row, base = g + 8 * (register % 2), t * each + half * (register // 2)
            words.append(sum((a[row][base + i] & mask) << bits * i for i in range(each)))
        for register in range(2):
            words.append(sum((b[t * each + half * register + i][g] & mask) << bits * i for i in range(each)))
        words += [c[g + 8 * (j // 2)][2 * t + j % 2] & 0xFFFFFFFF for j in range(4)]
    return struct.pack("=320I", *words)


def gather(a, b, c):
    """The 32 lanes' d0 to d3, as s32: a sum past its ends wraps."""
    columns = list(zip(*b))
    dense = [[(sum(map(int.__mul__, row, column)) + add - LOW) % (1 << 32) + LOW for column, add in zip(columns, adds)] for row, adds in zip(a, c)]
    return [dense[lane // 4 + 8 * (j // 2)][lane % 4 * 2 + j % 2] for lane in range(32) for j in range(4)]


def instruction(exe, name, data, expected):
    r = run(exe, "run", name, len(expected) // 128, input=data)
    need(r.returncode == 0 and len(r.stdout) == 4 * len(expected), f"{name}: exit {r.returncode} {r.stderr}")
    got = struct.unpack(f"={len(expected)}i", r.stdout)
    return [i for i, pair in enumerate(zip(got, expected)) if pair[0] != pair[1]]


def faulty(name, bits, a, b, c):
    if name == "B unsigned":
        return gather(a, [[v & (1 << bits) - 1 for v in row] for row in b], c)
    return gather(a, b, [[0] * 8] * 16 if name == "no C" else [[row[j ^ 1] for j in range(8)] for row in c])


def stops(exe, message, *command, data=b""):
    r = run(exe, *command, input=data)
    need(r.returncode == -signal.SIGABRT and not r.stdout and r.stderr.startswith(f"cuda_emu: {message} (".encode()), f"{command}: {r.returncode} {r.stderr}")


def main():
    r = run(sys.executable, "-IB", HERE.parent / "vote_lane/source.py", ROOT, text=True)
    need(r.returncode == 0, f"nothing is built: a product can read an operand where no lane runs\n{r.stdout}{r.stderr}")
    with tempfile.TemporaryDirectory(prefix="int-mma-") as temp, ThreadPoolExecutor(4) as pool:
        out = Path(temp)

        def built(name, fault=None):
            folder = out / name.replace(" ", "-")
            shutil.copytree(ROOT / "emu", folder / "emu")
            if fault:
                header = folder / "emu/mma_int.h"
                need(header.read_text().count(fault[0]) == 1, f"no place for the fault: {name}")
                header.write_text(header.read_text().replace(*fault))
            exe = folder / "check"
            tool("g++", *FLAGS, f"-I{folder / 'emu'}", f"-I{folder / 'emu/include'}", HERE / "check.cpp", folder / "emu/cuda_emu.cpp", "-o", exe)
            return exe

        jobs = {name: pool.submit(built, name, fault) for name, fault in (("good", None), *FAULTS.items())}
        exe = {name: job.result() for name, job in jobs.items()}

        def judged(name, bits):
            every = list(tiles(bits))
            data = b"".join(scatter(bits, *tile) for tile in every)
            expected = [v for tile in every for v in gather(*tile)]
            bad = instruction(exe["good"], name, data, expected)
            need(not bad, f"{name}: {len(bad)} wrong values, the first at {bad[:1]}")
            wrapped = sum(any(not LOW <= sum(map(int.__mul__, row, column)) + add <= HIGH for row, adds in zip(a, c) for column, add in zip(zip(*b), adds))
                          for a, b, c in every)
            need(wrapped >= 3, f"{name}: only {wrapped} products go past an end of s32")  # two extremes past the lower end, one past the upper
            print(f"ok {name}: {len(every)} products, {len(expected)} values, {wrapped} products past an end of s32", flush=True)
            for fault in FAULTS:
                wrong = [v for tile in every for v in faulty(fault, bits, *tile)]
                need(wrong != expected and not instruction(exe[fault], name, data, wrong), f"{name}, {fault}: not the predicted values")
                print(f"ok {name}, {fault}: {sum(map(int.__ne__, wrong, expected))} wrong values, as predicted", flush=True)
            for mode, message in (("partial", "a warp instruction this lane does not take part in"), ("mixed", "the lanes of a warp are at different instructions"),
                                  ("other", "the lanes of a warp are at different instructions"),
                                  *((mode, f"mma_{name} needs aligned nonnull fragments") for mode in ("null-a", "null-b", "null-c", "null-d", "offset"))):
                stops(exe["good"], message, mode, name, 1, data=bytes(1280))
            print(f"ok {name}: 8 misuses stop", flush=True)

        for job in [pool.submit(judged, name, bits) for name, bits in (("u4s4", 4), ("u8s8", 8))]:
            job.result()
        for name, message in EVERY.items():
            stops(exe["good"], message, "host", name)
            stops(exe["good"], message, "callback", name)
        print(f"ok {len(EVERY)} matrix products with null pointers stop on the host and in a callback, before they read one")


if __name__ == "__main__":
    main()
