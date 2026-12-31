# SPDX-License-Identifier: Apache-2.0
import operator
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
ORDERS = ("ascending", "descending", "seeded:17")
LANES = ((2, 25), (1, 9, 16, 30), (0, 7, 13, 22, 31), (11,))
OPERANDS = (
    (0x8000000100000005, 0x8000000100000005),
    (0x9000000200000001, 0x1000000200000004, 0x8000000000000005,
     0x4000000100000008),
    (0xF000000800000010, 0x1000000800000010, 0x0100000000000020,
     0x8000000000000020, 0x6100000000000000),
    (0xD000000000000007,),
)
OR_DIFFERENCES = [25, 41, 48, 62, 71, 77, 86, 95]


def records(combine=operator.xor):
    active = {}
    for block, lanes in enumerate(LANES):
        prefix = 0
        for rank, (lane, operand) in enumerate(zip(lanes, OPERANDS[block], strict=True)):
            prefix = combine(prefix, operand)
            active[32 * block + lane] = rank, len(lanes), prefix
    return b"".join(
        ROW.pack(0x527A0000 + i, 0xB10C0000 + i,
                 *active.get(i, (0xFFFFFFFF, 0xFFFFFFFF, 0xD4A0000020000000 + i)))
        for i in range(128)
    )


def main(executable):
    capture_dir = Path(__file__).parent
    expected = (capture_dir / "gb10.bin").read_bytes()
    or_reference = (capture_dir / "gb10-or-control.bin").read_bytes()
    if expected != records() or or_reference != records(operator.or_):
        raise ValueError("GB10 capture differs from the CPU expectation")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "or-control"], env=env, timeout=30)
        if normal != expected or control != or_reference:
            raise ValueError(f"{order}: prefix, lane mapping or guard mismatch")
        pairs = zip(ROW.iter_unpack(normal), ROW.iter_unpack(control), strict=True)
        changed = [i for i, (a, b) in enumerate(pairs) if a != b]
        if changed != OR_DIFFERENCES:
            raise ValueError(f"{order}: unexpected OR-control differences {changed}")
        print(f"{order}: both {len(normal)}-byte records match; OR changes eight prefixes; "
              "116 inactive rows and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
