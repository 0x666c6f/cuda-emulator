# SPDX-License-Identifier: Apache-2.0
import operator
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
ORDERS = ("ascending", "descending", "seeded:17")
LANES = ((2, 12, 29), (0, 7, 14, 21, 31), (5, 25), (13,))
OPERANDS = (
    (0x8000000000000001, 0x8000000200000001, 0x4000000100000008),
    (0x4000000100000010, 0x2000000200000010, 0x2000000400000020,
     0x8000000000000040, 0x0800000800000080),
    (0x9000000000000100, 0x0400001000000200),
    (0xB000000000000055,),
)
XOR_DIFFERENCES = [29, 46, 53, 63]


def records(combine=operator.or_):
    active = {}
    for block, lanes in enumerate(LANES):
        prefix = 0
        for rank, (lane, operand) in enumerate(zip(lanes, OPERANDS[block], strict=True)):
            active[32 * block + lane] = rank, len(lanes), prefix
            prefix = combine(prefix, operand)
    return b"".join(
        ROW.pack(0x527A0000 + i, 0xB10C0000 + i,
                 *active.get(i, (0xFFFFFFFF, 0xFFFFFFFF, 0xD4A0000020000000 + i)))
        for i in range(128)
    )


def main(executable):
    capture_dir = Path(__file__).parent
    expected = (capture_dir / "gb10.bin").read_bytes()
    xor_reference = (capture_dir / "gb10-xor-control.bin").read_bytes()
    if expected != records() or xor_reference != records(operator.xor):
        raise ValueError("GB10 capture differs from the CPU expectation")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "xor-control"], env=env, timeout=30)
        if normal != expected or control != xor_reference:
            raise ValueError(f"{order}: prefix, lane mapping or guard mismatch")
        pairs = zip(ROW.iter_unpack(normal), ROW.iter_unpack(control), strict=True)
        changed = [i for i, (a, b) in enumerate(pairs) if a != b]
        if changed != XOR_DIFFERENCES:
            raise ValueError(f"{order}: unexpected XOR-control differences {changed}")
        print(f"{order}: both {len(normal)}-byte records match; XOR changes four prefixes; "
              "117 inactive rows and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
