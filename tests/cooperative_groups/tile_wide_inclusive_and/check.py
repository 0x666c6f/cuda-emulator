# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIQ")
EXPECTED = (
    (0xF0000000FFFF00FF, 0xB0000000FF0F000F, 0x90000000F00F000F, 0x80000000F00F000F),
    (0x80000001FFFFFFFF, 0x8000000000FF00FF, 0x00000000000000FF, 0x000000000000000F),
    (0x80000000FF00FF00, 0x00000000FF00FF00, 0x00000000F000FF00, 0x000000000000FF00),
    (0x80000001000000FF, 0x80000001000000FF, 0x80000001000000FF, 0x000000000000000F),
)
LOW_ONLY = tuple(tuple(value & 0xFFFFFFFF for value in row) for row in EXPECTED)
ORDERS = ("ascending", "descending", "seeded:17")


def records(results):
    return b"".join(
        ROW.pack(0x527A0000 + i, 0xB10C0000 + i,
                 results[i // 32][i % 32] if i % 32 < 4 else 0xD4A0000020000000 + i)
        for i in range(128)
    )


def main(executable):
    expected = Path(__file__).with_name("gb10.bin").read_bytes()
    low_only = Path(__file__).with_name("gb10-control.bin").read_bytes()
    if expected != records(EXPECTED) or low_only != records(LOW_ONLY):
        raise ValueError("GB10 capture or guard mismatch")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "low-word-only"], env=env, timeout=30)
        if normal != expected or control != low_only:
            raise ValueError(f"{order}: result or guard mismatch")
        pairs = zip(ROW.iter_unpack(normal), ROW.iter_unpack(control))
        differences = [(i, a[2] ^ b[2]) for i, (a, b) in enumerate(pairs) if a != b]
        if [i for i, _ in differences] != [0, 1, 2, 3, 32, 33, 64, 96, 97, 98]:
            raise ValueError(f"{order}: unexpected low-word-only control locations")
        if any(delta & 0xFFFFFFFF for _, delta in differences):
            raise ValueError(f"{order}: a low word changed")
        print(f"{order}: both {len(normal)}-byte records match; ten upper words change, "
              "112 inactive values and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
