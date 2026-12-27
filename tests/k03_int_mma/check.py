# SPDX-License-Identifier: Apache-2.0
"""The integer `mma` of u4 with s4 and of u8 with s8, against a dense product.

    python3 -IB tests/k03_int_mma/check.py"""

from pathlib import Path
import random
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = "-std=c++17 -O1 -g -no-pie -fno-crossjumping -fno-optimize-sibling-calls -Wno-attributes -U_FORTIFY_SOURCE -fno-strict-aliasing -fno-extern-tls-init -ffp-contract=off".split()
B_UNSIGNED = ("(int)(in[4u + half] << up) >>", "(int)(in[4u + half] << up >>", "(32u - Bits);\n      }", "(32u - Bits));\n      }")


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
    """(A 16 x K unsigned, B K x 8 signed): every pair of values, in every k-slot at least once, the extremes, and random ones."""
    rng, depth, values, half = random.Random(355 + bits), 256 // bits, 1 << bits, 1 << (bits - 1)
    one = [(u, s) for u in range(0, values, 16) for s in range(-half, half, 8)]
    for i in range(max(len(one), depth * len(one) if bits == 4 else 0)):
        (u, s), slot = one[i % len(one)], i // len(one) if bits == 4 else i % depth
        yield ([[u + r if k == slot else 0 for k in range(depth)] for r in range(16)],
               [[s + c if k == slot else 0 for c in range(8)] for k in range(depth)])
    for u, s in ((values - 1, -half), (values - 1, half - 1), (0, -half), (half, -1)):
        yield [[u] * depth for _ in range(16)], [[s] * 8 for _ in range(depth)]
    for _ in range(64):
        yield ([[rng.randrange(values) for _ in range(depth)] for _ in range(16)], [[rng.randrange(-half, half) for _ in range(8)] for _ in range(depth)])


def scatter(bits, a, b):
    """The 32 lanes' a0 to a3, b0, b1. Element i of a lane's A fragment has row g where i / each is even, else g + 8."""
    each, half, mask, words = 32 // bits, 128 // bits, (1 << bits) - 1, []
    for lane in range(32):
        g, t = divmod(lane, 4)
        for register in range(4):
            row, base = g + 8 * (register % 2), t * each + half * (register // 2)
            words.append(sum((a[row][base + i] & mask) << bits * i for i in range(each)))
        for register in range(2):
            words.append(sum((b[t * each + half * register + i][g] & mask) << bits * i for i in range(each)))
    return struct.pack("=192I", *words)


def gather(a, b):
    """The 32 lanes' d0 to d3."""
    columns = list(zip(*b))
    dense = [[sum(map(int.__mul__, row, column)) for column in columns] for row in a]
    return [dense[lane // 4 + 8 * (j // 2)][lane % 4 * 2 + j % 2] for lane in range(32) for j in range(4)]


def instruction(exe, name, data, expected):
    r = run(exe, "run", name, len(expected) // 128, input=data)
    need(r.returncode == 0 and len(r.stdout) == 4 * len(expected), f"{name}: exit {r.returncode} {r.stderr}")
    got = struct.unpack(f"={len(expected)}i", r.stdout)
    return [i for i, pair in enumerate(zip(got, expected)) if pair[0] != pair[1]]


def main():
    with tempfile.TemporaryDirectory(prefix="k03-int-mma-") as temp:
        out = Path(temp)
        # The header with B read as unsigned: what the seeded mutant must give is known, too.
        header = (HERE / "int_mma.h").read_text()
        for old, new in zip(B_UNSIGNED[::2], B_UNSIGNED[1::2]):
            need(header.count(old) == 1, "the mutant does not apply")
            header = header.replace(old, new)
        (out / "mutant").mkdir()
        (out / "mutant/int_mma.h").write_text(header)

        exe = {}
        for name, first in (("both", HERE), ("mutant", out / "mutant")):
            exe[name] = out / f"{name}.exe"
            tool("g++", *FLAGS, f"-I{first}", f"-I{ROOT / 'emu'}", f"-I{ROOT / 'emu/include'}", HERE / "check.cpp", ROOT / "emu/cuda_emu.cpp", "-o", exe[name])

        for name, bits in (("u4s4", 4), ("u8s8", 8)):
            data, expected, wrong = bytearray(), [], []
            for a, b in tiles(bits):
                data += scatter(bits, a, b)
                expected += gather(a, b)
                wrong += gather(a, [[v & (1 << bits) - 1 for v in row] for row in b])
            bad = instruction(exe["both"], name, data, expected)
            need(not bad, f"{name}: {len(bad)} wrong values, the first at {bad[:1]}")
            print(f"ok {name}: {len(expected) // 128} products, {len(expected)} values, {min(expected)} to {max(expected)}", flush=True)
            need(not instruction(exe["mutant"], name, data, wrong), f"{name}: the mutant is not the predicted one")
            print(f"ok {name} with B unsigned: {len(instruction(exe['mutant'], name, data, expected))} wrong values, as predicted", flush=True)
            for mode, message in (("host", "an integer mma outside a running fiber"), ("partial", "a warp instruction this lane does not take part in"),
                                  ("mixed", "the lanes of a warp are at different instructions"), ("other", "the lanes of a warp are at different instructions")):
                r = run(exe["both"], mode, name, 1, input=bytes(768))
                need(r.returncode == -signal.SIGABRT and r.stderr.startswith(f"cuda_emu: {message} (".encode()), f"{name} {mode}: {r.returncode} {r.stderr}")
            print(f"ok {name}: 4 misuses stop", flush=True)


if __name__ == "__main__":
    main()
