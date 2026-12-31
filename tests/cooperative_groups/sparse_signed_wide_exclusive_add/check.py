# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
ORDERS = ("ascending", "descending", "seeded:17")
LANES = ((2, 11, 20, 29), (0, 7, 15, 23, 31), (5, 25), (17,))
OPERANDS = (
    (0xfffffffe, 0x5, -0x100000008, -0x7),
    (-0x100000004, -0x4, 0x10000000a, -0x2, 0x300000001),
    (0x200000003, -0x100000006),
    (-0x200000005,),
)
WORD_MASK = (1 << 64) - 1
INCLUSIVE_DIFFERENCES = [2, 11, 20, 29, 32, 39, 47, 55, 63, 69, 89, 113]


def records(inclusive=False):
    active = {}
    for block, lanes in enumerate(LANES):
        prefix = 0
        for rank, (lane, operand) in enumerate(zip(lanes, OPERANDS[block], strict=True)):
            updated = prefix + operand
            value = updated if inclusive else prefix
            active[32 * block + lane] = rank, len(lanes), value & WORD_MASK
            prefix = updated
    return b"".join(
        ROW.pack(0x527A0000 + i, 0xB10C0000 + i,
                 *active.get(i, (0xFFFFFFFF, 0xFFFFFFFF, 0xD4A0000020000000 + i)))
        for i in range(128)
    )


def main(executable):
    capture_dir = Path(__file__).parent
    expected = (capture_dir / "gb10.bin").read_bytes()
    inclusive_reference = (capture_dir / "gb10-inclusive-control.bin").read_bytes()
    if expected != records() or inclusive_reference != records(inclusive=True):
        raise ValueError("GB10 capture differs from the CPU expectation")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "inclusive-control"], env=env, timeout=30)
        if normal != expected or control != inclusive_reference:
            raise ValueError(f"{order}: prefix, lane mapping or guard mismatch")
        pairs = zip(ROW.iter_unpack(normal), ROW.iter_unpack(control), strict=True)
        changed = [i for i, (a, b) in enumerate(pairs) if a != b]
        if changed != INCLUSIVE_DIFFERENCES:
            raise ValueError(f"{order}: unexpected inclusive-control differences {changed}")
        print(f"{order}: both {len(normal)}-byte records match; inclusive sum changes 12 prefixes; "
              "116 inactive rows and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
