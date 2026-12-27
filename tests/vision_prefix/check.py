"""Exact integer oracle for the standalone vision prefix grids."""

import hashlib
import struct
import subprocess
import sys

ROWS, N, K = 127, 24, 40
FEW = 43
PAD = 128


def guarded(payload, tag):
    return bytes([tag]) * PAD + payload + bytes([tag ^ 255]) * PAD


def fp32(values):
    return b"".join(struct.pack("<f", v) for v in values)


def bf16(v):
    raw = struct.pack("<f", v)
    if raw[:2] != b"\0\0":
        raise ValueError("inexact BF16 weight")
    return raw[2:]


def check(label, got, want):
    if len(got) != len(want):
        raise ValueError(f"{label}: got {len(got)} bytes, expected {len(want)}")
    if got != want:
        i = next(i for i, (a, b) in enumerate(zip(got, want)) if a != b)
        raise ValueError(f"{label}: byte {i} is {got[i]:02x}, expected {want[i]:02x}")


def main(exe):
    if sys.byteorder != "little":
        raise SystemExit("requires little-endian host")

    # Numerators in units of 1/16 (x), 1/32 (w) and 1/16 (residual).
    # Only the first term is odd, so no dot can vanish into the old y.
    x = [[2 * (r % 15) - 13] + [2 * (((r * K + j) * 73 % 251) % 31 - 15)
                                for j in range(1, K)] for r in range(ROWS)]
    w = [[2 * (c % 11) - 9] + [((c * K + j) * 47 % 127) % 31 - 15
                               for j in range(1, K)] for c in range(N)]
    residual = [(-1 if i % 2 else 1) * (1 + i % 23) for i in range(ROWS * N)]
    dots = [sum(a * b for a, b in zip(row, col)) for row in x for col in w]
    expected = {
        "NONE": fp32(d / 512 for d in dots),
        "ADD": fp32((d + 32 * v) / 512 for d, v in zip(dots, residual)),
    }
    initial = {"NONE": fp32([12345.5] * len(dots)), "ADD": fp32(v / 16 for v in residual)}
    weights = guarded(b"".join(bf16(v / 32) for col in w for v in col), 0x37)

    def launch(count, mode, fault=False):
        shape = "full" if count == ROWS else "prefix"
        arg = "omit-residual" if fault else mode
        label = f"{shape} {arg}"
        inputs = guarded(fp32(v / 16 for row in x[:count] for v in row), 0x19) + weights
        before = inputs + guarded(initial[mode], 0x5D)
        got = subprocess.run([exe, shape, arg], input=before, stdout=subprocess.PIPE,
                             check=True, timeout=10).stdout
        end = count * N * 4
        # The fault must change every active ADD word to the NONE result.
        # It must preserve the ADD tail, input bytes and all six guards.
        want = expected["NONE" if fault else mode][:end]
        check(label, got, inputs + guarded(want + initial[mode][end:], 0x5D))
        start = len(inputs) + PAD
        return got[start:start + end]

    for mode in ("NONE", "ADD"):
        full = launch(ROWS, mode)
        check(mode + " full repeat", launch(ROWS, mode), full)
        prefix = launch(FEW, mode)
        check(mode + " prefix repeat", launch(FEW, mode), prefix)
        check(mode + " prefix vs full", prefix, full[:FEW * N * 4])
        for shape, payload in (("full", full), ("prefix", prefix)):
            print(mode, shape, "twice", hashlib.sha256(payload).hexdigest())

    bad = launch(FEW, "ADD", fault=True)
    changes = sum(bad[i:i + 4] != expected["ADD"][i:i + 4] for i in range(0, len(bad), 4))
    if changes != FEW * N:
        raise ValueError(f"omitted residual changed only {changes} words")
    print("8 clean grids matched; omitted residual rejected:", changes, "wrong words")


if __name__ == "__main__":
    main(sys.argv[1])
