# SPDX-License-Identifier: Apache-2.0
"""Replay the captured signed FP32 midpoint, cancellation and underflow cases."""
from hashlib import sha256
import lzma
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MODES = ("rn", "rz", "rd", "ru")
ROWS = 10000
INPUT = "c68fb22a765ccfe6dd02f5a766a66c45b520c26d7c9d5e584b77aece9415381a"
FUSED = "ba1ef39412bd5a44249541719a33c53df6a587c29f0b184bbec14ba4863ba890"
CONTROLS = {
    "fused": (FUSED, [0, 0, 0, 0]),
    "split": ("5017643a6bd2fdd8ed874fa31dde9c954136cfee41c83bfa3f9b0193a4a7de47",
              [4500, 3900, 2900, 2900]),
    "swap": ("859fe02aa4a5f446508a4ddfa194359d79ab60cdb07142682bc98e4673850fb9",
             [20000, 20000, 20000, 20000]),
}


def read(name, size, digest):
    data = lzma.decompress((HERE / name).read_bytes())
    if len(data) != size or sha256(data).hexdigest() != digest:
        raise ValueError(f"{name} has unexpected size or SHA-256")
    return data


def main():
    binary, arm = sys.argv[1:]
    inputs = read("inputs.xz", ROWS * 24, INPUT)
    fused = read("fused.xz", ROWS * 32, FUSED)
    got = subprocess.run([binary, arm], input=inputs, stdout=subprocess.PIPE,
                         check=True, timeout=15).stdout
    if len(got) != len(fused):
        raise ValueError(f"Expected {len(fused)} bytes, received {len(got)}")
    digest, want_counts = CONTROLS[arm]
    counts = [0] * len(MODES)
    first = None
    for i, ((a,), (b,)) in enumerate(zip(struct.iter_unpack("<I", got), struct.iter_unpack("<I", fused), strict=True)):
        if a != b:
            mode = (i // 2) % len(MODES)
            counts[mode] += 1
            if first is None:
                first = f"row {i//8} {MODES[mode]} lane {i%2}: {a:08x}, expected fused {b:08x}"
    if counts != want_counts or sha256(got).hexdigest() != digest:
        raise ValueError(f"{arm} disagrees with capture; {first or 'no changed words'}, counts {counts}")
    print(f"{arm}: {len(got)//4} GB10 words matched; mismatches against fused words by mode {dict(zip(MODES, counts))}")


if __name__ == "__main__":
    main()
