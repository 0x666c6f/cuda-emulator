# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIQ")
EXPECTED = (0x8000000000000002, 0x8000000180000000, 0x80000021FFFFFFFF, 0x0000000280000000)
UNSIGNED = (0x0000000000000000, 0x8000000180000000, 0x00000001FFFFFFFF, 0x0000000280000000)
ORDERS = ("ascending", "descending", "seeded:17")


def records(results):
    return b"".join(
        ROW.pack(0x527A0000 + i, 0xB10C0000 + i,
                 results[i // 32] if i % 32 < 4 else 0xD4A0000020000000 + i)
        for i in range(128)
    )


def main(executable):
    expected = records(EXPECTED)
    unsigned = records(UNSIGNED)
    captures = (("gb10.bin", expected), ("gb10-control.bin", unsigned))
    for filename, reference in captures:
        if Path(__file__).with_name(filename).read_bytes() != reference:
            raise ValueError(f"{filename}: GB10 record mismatch")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "unsigned-order"], env=env, timeout=30)
        if normal != expected or control != unsigned:
            raise ValueError(f"{order}: result or guard mismatch")
        changed = [i for i, (a, b) in enumerate(zip(ROW.iter_unpack(normal), ROW.iter_unpack(control)))
                   if a != b]
        if changed != [0, 1, 2, 3, 64, 65, 66, 67]:
            raise ValueError(f"{order}: unexpected unsigned-order control differences {changed}")
        print(f"{order}: both {len(normal)}-byte records match; unsigned-order control alters eight active results")


if __name__ == "__main__":
    main(sys.argv[1])
