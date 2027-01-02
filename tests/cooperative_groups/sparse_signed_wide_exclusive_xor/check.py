# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
ORDERS = ("ascending", "descending", "seeded:17")
LANES = ((3, 8, 15, 23, 31), (6, 28), (0, 10, 19, 26), (17,))
OPERANDS = (
    (0x8000000300000009, 0x8000000100000005, 0x000000020000000C,
     0xA000000400000012, 0xC000000000000021),
    (0x7000000000000011, 0x8000000000000040),
    (0xE000000100000011, 0x8000000100000022, 0x6000000000000033,
     0x9000000900000044),
    (0xB000000000000055,),
)
INCLUSIVE_DIFFERENCES = [3, 8, 15, 23, 31, 38, 60, 64, 74, 83, 90, 113]


def records(inclusive=False):
    active = {}
    for block, lanes in enumerate(LANES):
        prefix = 0
        for rank, (lane, operand) in enumerate(zip(lanes, OPERANDS[block], strict=True)):
            updated = prefix ^ operand
            active[32 * block + lane] = rank, len(lanes), updated if inclusive else prefix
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
        print(f"{order}: both {len(normal)}-byte records match; inclusive XOR changes 12 prefixes; "
              "116 inactive rows and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
