# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIQ")
EXPECTED = (
    (0, 0xF0FF00FFAABBCCDD, 0x00FF00FF8899CCDD, 0x000F00030011CCDD),
    (0, 0x8000000000FF00FF, 0x8000000000000000, 0x8000000000000000),
    (0, 0x00000001F000000F, 0x00000000F000000F, 0x00000000F0000001),
    (0, 0x1234567887654321, 0x1234567887654321, 0),
)
AND_IDENTITY = tuple((0xFFFFFFFFFFFFFFFF, *row[1:]) for row in EXPECTED)
ORDERS = ("ascending", "descending", "seeded:17")


def records(results):
    return b"".join(
        ROW.pack(0x527A0000 + i, 0xB10C0000 + i,
                 results[i // 32][i % 32] if i % 32 < 4 else 0xD4A0000020000000 + i)
        for i in range(128)
    )


def main(executable):
    expected = Path(__file__).with_name("gb10.bin").read_bytes()
    and_identity = Path(__file__).with_name("gb10-control.bin").read_bytes()
    if expected != records(EXPECTED) or and_identity != records(AND_IDENTITY):
        raise ValueError("GB10 capture or guard mismatch")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "and-identity"], env=env, timeout=30)
        if normal != expected or control != and_identity:
            raise ValueError(f"{order}: result or guard mismatch")
        changed = [i for i, (a, b) in enumerate(zip(ROW.iter_unpack(normal), ROW.iter_unpack(control)))
                   if a != b]
        if changed != [0, 32, 64, 96]:
            raise ValueError(f"{order}: unexpected and-identity control differences {changed}")
        print(f"{order}: both {len(normal)}-byte records match; and-identity control changes four rank-zero results; 112 inactive values and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
