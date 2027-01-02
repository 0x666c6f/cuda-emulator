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
LANES = ((2, 11, 30), (1, 6, 14, 25, 31), (4, 10, 19, 27), (28,))
OPERANDS = (
    (0x8000000000000001, 0x8000000000000002, 0x0100000080000000),
    (0x8000000000000001, 0x4000000000000001, 0x2000000000000002,
     0x1000000000000004, 0x0100000080000000),
    (0x8000000000000001, 0x8000000000000001, 0x4000000000000002, 0x0100000080000000),
    (0x0100000080000000,),
)
DIFFERENCES = [30, 46, 57, 63, 83, 91]



def records(op):
    active = {
        32 * block + lane: (rank, len(lanes), prefix)
        for block, lanes in enumerate(LANES)
        for rank, (lane, prefix) in enumerate(zip(lanes, accumulate(OPERANDS[block][:-1], op, initial=0), strict=True))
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
        print(f"{order}: both {len(normal)}-byte records match; OR changes six prefixes; "
              "13 active ranks, 115 inactive rows and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
