# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIQQ")
EXPECTED = (
    ((0x0000000000000000, 0xFFFFFFFFFFFFFFFF), (0xFFFFFFFFFFFFFFFE, 0xFFFFFFFFFFFFFFFF), (0x0000000000000000, 0x0000000000000000), (0x0000000180000000, 0x0000000180000000)),
    ((0x0000000000000000, 0x0000000100000000), (0x8000000080000000, 0x0000000100000000), (0x80000000FFFFFFFF, 0x0000000100000000), (0x7FFFFFFEFFFFFFFF, 0x7FFFFFFEFFFFFFFF)),
    ((0x0000000000000000, 0x80000000FFFFFFFF), (0xFFFFFFFE00000000, 0xFFFFFFFE00000000), (0xFFFFFFFE80000000, 0xFFFFFFFE80000000), (0xFFFFFFFEFFFFFFFF, 0xFFFFFFFEFFFFFFFF)),
    ((0x0000000000000000, 0xFFFFFFFFFFFFFFFF), (0x8000000000000001, 0xFFFFFFFFFFFFFFFF), (0x80000000FFFFFFFF, 0xFFFFFFFFFFFFFFFF), (0x80000000FFFFFFFF, 0xFFFFFFFFFFFFFFFF)),
)
UNSIGNED = (
    ((0x0000000000000000, 0xFFFFFFFFFFFFFFFF), (0xFFFFFFFFFFFFFFFE, 0xFFFFFFFFFFFFFFFF), (0xFFFFFFFFFFFFFFFE, 0xFFFFFFFFFFFFFFFF), (0xFFFFFFFFFFFFFFFE, 0xFFFFFFFFFFFFFFFF)),
    ((0x0000000000000000, 0x0000000100000000), (0x8000000080000000, 0x8000000080000000), (0x80000000FFFFFFFF, 0x80000000FFFFFFFF), (0x80000000FFFFFFFF, 0x80000000FFFFFFFF)),
    ((0x0000000000000000, 0x80000000FFFFFFFF), (0xFFFFFFFE00000000, 0xFFFFFFFE00000000), (0xFFFFFFFE80000000, 0xFFFFFFFE80000000), (0xFFFFFFFEFFFFFFFF, 0xFFFFFFFEFFFFFFFF)),
    ((0x0000000000000000, 0xFFFFFFFFFFFFFFFF), (0x8000000000000001, 0xFFFFFFFFFFFFFFFF), (0x80000000FFFFFFFF, 0xFFFFFFFFFFFFFFFF), (0x80000000FFFFFFFF, 0xFFFFFFFFFFFFFFFF)),
)
ORDERS = ("ascending", "descending", "seeded:17")
CHANGES = [(2, 0), (2, 1), (3, 0), (3, 1), (33, 1), (34, 1), (35, 0), (35, 1)]


def records(results):
    data = bytearray()
    for i in range(128):
        rank = i % 32
        if rank < 4:
            prefix, seeded = results[i // 32][rank]
        else:
            prefix, seeded = 0xD4A0000020000000 + i, 0xE7D0000040000000 + i
        data.extend(ROW.pack(0x527A0000 + i, 0xB10C0000 + i, prefix, seeded))
    return bytes(data)


def main(executable):
    expected = Path(__file__).with_name("gb10.bin").read_bytes()
    unsigned = Path(__file__).with_name("gb10-control.bin").read_bytes()
    if expected != records(EXPECTED) or unsigned != records(UNSIGNED):
        raise ValueError("GB10 capture or guard mismatch")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "unsigned-order"], env=env, timeout=30)
        if normal != expected or control != unsigned:
            raise ValueError(f"{order}: result or guard mismatch")
        pairs = zip(ROW.iter_unpack(normal), ROW.iter_unpack(control))
        changes = [(i, f) for i, (a, b) in enumerate(pairs)
                   for f, (x, y) in enumerate(zip(a[2:], b[2:])) if x != y]
        if changes != CHANGES:
            raise ValueError(f"{order}: unexpected unsigned-order differences {changes}")
        print(f"{order}: both {len(normal)}-byte records match; unsigned ordering changes "
              "three raw and five seeded prefixes; 224 inactive words and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
