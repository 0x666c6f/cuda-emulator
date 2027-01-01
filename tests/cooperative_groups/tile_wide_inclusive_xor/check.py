# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIQ")
EXPECTED = (
    (0xF0F0F0F011111111, 0, 0x0000000122222222, 0),
    (0x11111111, 0x8000000000000000, 0x8000000122222222, 0x0000000100000000),
    (0x80000000FFFFFFFF, 0x7FFFFFFF, 0x8000000000000000, 0x8000000000000001),
    (0xFFFFFFFF, 0x7FFFFFFF, 0, 1),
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
        if [i for i, _ in differences] != [0, 2, 33, 34, 35, 64, 66, 67]:
            raise ValueError(f"{order}: unexpected low-word-only control locations")
        if any(delta & 0xFFFFFFFF for _, delta in differences):
            raise ValueError(f"{order}: a low word changed")
        print(f"{order}: both {len(normal)}-byte records match; eight upper words change, "
              "112 inactive values and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
