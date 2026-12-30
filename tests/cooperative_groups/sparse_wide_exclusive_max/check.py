# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
ORDERS = ("ascending", "descending", "seeded:17")
LANES = ((1, 9, 21, 30), (4, 15, 27), (0, 6, 13, 20, 31), (17,))
OPERANDS = (
    (0x7000000000000011, 0x9000000000000022, 0x6000000000000033,
     0xF000000000000044),
    (0x1000000000000055, 0xA000000000000066, 0xE000000000000077),
    (0x8000000000000088, 0x2000000000000099, 0xC0000000000000AA,
     0x30000000000000BB, 0xFF000000000000CC),
    (0xD0000000000000DD,),
)
SIGNED_DIFFERENCES = [21, 30, 59, 77, 84, 95]


def records(signed_order=False):
    active = {}
    sign_bit = (1 << 63) if signed_order else 0
    for block, lanes in enumerate(LANES):
        operands = OPERANDS[block]
        for rank, lane in enumerate(lanes):
            prefix = max(operands[:rank], key=lambda word: word ^ sign_bit) if rank else 0
            active[32 * block + lane] = rank, len(lanes), prefix
    return b"".join(
        ROW.pack(0x527A0000 + i, 0xB10C0000 + i,
                 *active.get(i, (0xFFFFFFFF, 0xFFFFFFFF, 0xD4A0000020000000 + i)))
        for i in range(128)
    )


def main(executable):
    capture_dir = Path(__file__).parent
    expected = (capture_dir / "gb10.bin").read_bytes()
    signed_reference = (capture_dir / "gb10-signed-control.bin").read_bytes()
    if expected != records() or signed_reference != records(signed_order=True):
        raise ValueError("GB10 capture differs from the CPU expectation")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        signed = subprocess.check_output([executable, "signed-control"], env=env, timeout=30)
        if normal != expected or signed != signed_reference:
            raise ValueError(f"{order}: prefix, lane mapping or guard mismatch")
        rows = list(ROW.iter_unpack(normal))
        for block, lanes in enumerate(LANES[:-1]):
            last_prefix = rows[32 * block + lanes[-1]][-1]
            if last_prefix >> 32 == 0 or last_prefix >= OPERANDS[block][-1]:
                raise ValueError(f"{order}: group {block} last-operand exclusion mismatch")
        pairs = zip(rows, ROW.iter_unpack(signed), strict=True)
        changed = [i for i, (a, b) in enumerate(pairs) if a != b]
        if changed != SIGNED_DIFFERENCES:
            raise ValueError(f"{order}: unexpected signed-order differences {changed}")
        print(f"{order}: both {len(normal)}-byte records match; signed ordering changes six "
              "prefixes; four zero rank-zero outputs, 115 inactive rows and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
