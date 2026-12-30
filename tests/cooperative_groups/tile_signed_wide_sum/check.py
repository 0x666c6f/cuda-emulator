# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIQ")
EXPECTED = (0x0000000000000015, 0x00000002000000FF, 0xFFFFFFFEFFFFFFFB, 0)
LOW_ONLY = (0x15, 0xFF, 0xFFFFFFFB, 0)
ORDERS = ("ascending", "descending", "seeded:17")


def records(results):
    return b"".join(
        ROW.pack(0x527A0000 + i, 0xB10C0000 + i,
                 results[i // 32] if i % 32 < 4 else 0xD4A0000020000000 + i)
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
        changed = [i for i, (a, b) in enumerate(zip(ROW.iter_unpack(normal), ROW.iter_unpack(control)))
                   if a != b]
        if changed != [32, 33, 34, 35, 64, 65, 66, 67]:
            raise ValueError(f"{order}: unexpected low-word-only control differences {changed}")
        print(f"{order}: both {len(normal)}-byte records match; low-word-only control changes eight active results; 112 inactive values and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
