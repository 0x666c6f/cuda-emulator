# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
ORDERS = ("ascending", "descending", "seeded:17")
LANES = ((1, 5, 12, 18, 24, 31), (4, 16, 29), (0, 27), (14,))
OPERANDS = (
    (0xF000000F8000000F, 0xD000000780000007, 0x9000000380000003,
     0x8000000180000001, 0x0000000080000001, 0x1000000000000000),
    (0xC00000100000000F, 0x8000001000000007, 0x4000000000000000),
    (0xA000000280000005, 0x8000000080000001),
    (0x9000000200000091,),
)
INCLUSIVE_DIFFERENCES = [1, 5, 12, 18, 24, 31, 36, 48, 61, 64, 91, 110]


def records(inclusive=False):
    active = {}
    for block, lanes in enumerate(LANES):
        prefix = 0
        for rank, (lane, operand) in enumerate(zip(lanes, OPERANDS[block], strict=True)):
            updated = prefix & operand if rank else operand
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
        print(f"{order}: both {len(normal)}-byte records match; inclusive AND changes 12 prefixes; "
              "116 inactive rows and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
