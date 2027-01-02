# SPDX-License-Identifier: Apache-2.0
from itertools import accumulate
from operator import or_, xor
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
ORDERS = ("ascending", "descending", "seeded:17")
LANES = ((1, 7, 31), (0, 4, 13, 22, 30), (3, 9, 17, 28), (29,))
OPERANDS = (
    (0x8000000000000001, 0x8000000000000002, 0x4000000000000004),
    (0x8000000000000001, 0x4000000000000001, 0x2000000000000002,
     0x1000000000000004, 0x0800000080000000),
    (0x8000000000000001, 0x8000000000000001, 0x4000000000000002, 0x2000000000000004),
    (0x0080000000800080,),
)
DIFFERENCES = [7, 31, 36, 45, 54, 62, 73, 81, 92]


def records(op):
    active = {
        32 * block + lane: (rank, len(lanes), prefix)
        for block, lanes in enumerate(LANES)
        for rank, (lane, prefix) in enumerate(zip(lanes, accumulate(OPERANDS[block], op), strict=True))
    }
    return b"".join(
        ROW.pack(0x527A0000 + i, 0xB10C0000 + i,
                 *active.get(i, (0xFFFFFFFF, 0xFFFFFFFF, 0xD4A0000020000000 + i)))
        for i in range(128)
    )


def main(executable):
    expected = Path(__file__).with_name("gb10.bin").read_bytes()
    or_control = Path(__file__).with_name("gb10-control.bin").read_bytes()
    if expected != records(xor) or or_control != records(or_):
        raise ValueError("GB10 capture, lane mapping or guard mismatch")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "or-control"], env=env, timeout=30)
        if normal != expected or control != or_control:
            raise ValueError(f"{order}: prefix, lane mapping or guard mismatch")
        pairs = zip(ROW.iter_unpack(normal), ROW.iter_unpack(control), strict=True)
        changed = [i for i, (a, b) in enumerate(pairs) if a != b]
        if changed != DIFFERENCES:
            raise ValueError(f"{order}: unexpected OR control differences {changed}")
        print(f"{order}: both {len(normal)}-byte records match; OR changes nine prefixes; "
              "13 active ranks, 115 inactive rows and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
