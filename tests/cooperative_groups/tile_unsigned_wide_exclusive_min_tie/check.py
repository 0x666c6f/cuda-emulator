# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIQ")
EXPECTED = (
    (0x0000000000000000, 0x80000000FFFFFFFF, 0x8000000080000000, 0x800000007FFFFFFF),
    (0x0000000000000000, 0x9000000100000005, 0x9000000100000005, 0x9000000100000004),
    (0x0000000000000000, 0x0000000180000001, 0x0000000180000001, 0x0000000180000000),
    (0x0000000000000000, 0x0000000300000001, 0x0000000300000001, 0x0000000300000001),
)
EQUAL_VALUE = (
    (0x0000000000000000, 0x80000000FFFFFFFF, 0x8000000080000000, 0x8000000080000000),
    (0x0000000000000000, 0x9000000100000005, 0x9000000100000005, 0x9000000100000005),
    (0x0000000000000000, 0x0000000180000001, 0x0000000180000001, 0x0000000180000001),
    (0x0000000000000000, 0x0000000300000001, 0x0000000300000001, 0x0000000300000001),
)
ORDERS = ("ascending", "descending", "seeded:17")


def records(results):
    return b"".join(
        ROW.pack(0x527A0000 + i, 0xB10C0000 + i,
                 results[i // 32][i % 32] if i % 32 < 4 else 0xD4A0000020000000 + i)
        for i in range(128)
    )


def main(executable):
    expected = Path(__file__).with_name("gb10.bin").read_bytes()
    equal_value = Path(__file__).with_name("gb10-control.bin").read_bytes()
    if expected != records(EXPECTED) or equal_value != records(EQUAL_VALUE):
        raise ValueError("GB10 capture or guard mismatch")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "equal-value"], env=env, timeout=30)
        if normal != expected or control != equal_value:
            raise ValueError(f"{order}: result or guard mismatch")
        changed = [i for i, (a, b) in enumerate(zip(ROW.iter_unpack(normal), ROW.iter_unpack(control)))
                   if a != b]
        if changed != [3, 35, 67]:
            raise ValueError(f"{order}: unexpected equal-value control differences {changed}")
        print(f"{order}: both {len(normal)}-byte records match; equal-value control changes three final prefixes; 112 inactive values and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
