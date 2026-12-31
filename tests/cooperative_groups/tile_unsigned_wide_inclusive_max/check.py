# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIQ")
EXPECTED = (
    (0x0000000200000001, 0x8000000180000000, 0x8000000180000000, 0x80000001FFFFFFFF),
    (0x0000000200000001, 0x8000000180000000, 0x8000000180000000, 0x8000000180000000),
    (0x80000000FFFFFFFF, 0x80000000FFFFFFFF, 0x80000000FFFFFFFF, 0x80000000FFFFFFFF),
    (0x000000017FFFFFFF, 0x0000000180000000, 0x0000000180000000, 0x8000000000000000),
)
SIGNED = (
    (0x0000000200000001, 0x0000000200000001, 0x0000000200000001, 0x0000000200000001),
    (0x0000000200000001, 0x0000000200000001, 0x0000000200000001, 0x0000000200000001),
    (0x80000000FFFFFFFF, 0x80000000FFFFFFFF, 0x00000003FFFFFFFF, 0x7FFFFFFFFFFFFFFF),
    (0x000000017FFFFFFF, 0x0000000180000000, 0x0000000180000000, 0x0000000180000000),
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
    signed = Path(__file__).with_name("gb10-control.bin").read_bytes()
    if expected != records(EXPECTED) or signed != records(SIGNED):
        raise ValueError("GB10 capture or guard mismatch")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "signed-order"], env=env, timeout=30)
        if normal != expected or control != signed:
            raise ValueError(f"{order}: result or guard mismatch")
        changed = [i for i, (a, b) in enumerate(zip(ROW.iter_unpack(normal), ROW.iter_unpack(control)))
                   if a != b]
        if changed != [1, 2, 3, 33, 34, 35, 66, 67, 99]:
            raise ValueError(f"{order}: unexpected signed-order control differences {changed}")
        print(f"{order}: both {len(normal)}-byte records match; signed-order control changes nine active results; 112 inactive values and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
