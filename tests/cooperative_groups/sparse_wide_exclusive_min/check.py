# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
ORDERS = ("ascending", "descending", "seeded:17")
LANES = ((3, 16, 29), (0, 7, 14, 22, 31), (11,), (2, 12, 18, 24))
OPERANDS = (
    (0x9000000000000005, 0x9000000000000003, 1),
    (0x8000000000000101, 0x7000000000000202, 0x7000000000000103,
     0xF000000000000404, 5),
    (0x8000000000000063,),
    (0x2000000000000030, 0xA000000000000040, 0x2000000000000020, 0),
)
SIGNED_DIFFERENCES = [46, 54, 63, 114, 120]


def records(signed_order=False):
    active = {}
    sign_bit = (1 << 63) if signed_order else 0
    for block, lanes in enumerate(LANES):
        operands = OPERANDS[block]
        for rank, lane in enumerate(lanes):
            prefix = min(operands[:rank], key=lambda word: word ^ sign_bit) if rank else 0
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
        pairs = zip(ROW.iter_unpack(normal), ROW.iter_unpack(signed), strict=True)
        changed = [i for i, (a, b) in enumerate(pairs) if a != b]
        if changed != SIGNED_DIFFERENCES:
            raise ValueError(f"{order}: unexpected signed-order differences {changed}")
        print(f"{order}: both {len(normal)}-byte records match; signed ordering changes five "
              "prefixes; four zero rank-zero outputs, 115 inactive rows and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
