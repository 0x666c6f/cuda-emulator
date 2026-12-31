# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIQ")
EXPECTED = (
    (0x0000000000000000, 0x8000000000000001, 0x0000000000000000, 0x0000000100000002),
    (0x0000000000000000, 0x8000000000000001, 0x0000000000000003, 0x0000000100000002),
    (0x0000000000000000, 0x8000000000000001, 0xC000000000000000, 0x4000000000000002),
    (0x0000000000000000, 0x8000000000000001, 0xC000000000000003, 0xC000000100000007),
)
OR_CONTROL = (
    (0x0000000000000000, 0x8000000000000001, 0x8000000000000001, 0x8000000100000003),
    (0x0000000000000000, 0x8000000000000001, 0x8000000000000003, 0x8000000100000003),
    (0x0000000000000000, 0x8000000000000001, 0xC000000000000001, 0xC000000000000003),
    (0x0000000000000000, 0x8000000000000001, 0xC000000000000003, 0xC000000100000007),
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
    or_control = Path(__file__).with_name("gb10-control.bin").read_bytes()
    if expected != records(EXPECTED) or or_control != records(OR_CONTROL):
        raise ValueError("GB10 capture or guard mismatch")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "or-control"], env=env, timeout=30)
        if normal != expected or control != or_control:
            raise ValueError(f"{order}: result or guard mismatch")
        changed = [i for i, (a, b) in enumerate(zip(ROW.iter_unpack(normal), ROW.iter_unpack(control)))
                   if a != b]
        if changed != [2, 3, 34, 35, 66, 67]:
            raise ValueError(f"{order}: unexpected OR substitution differences {changed}")
        print(f"{order}: both {len(normal)}-byte records match; OR substitution changes six prefixes; 112 inactive values and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
