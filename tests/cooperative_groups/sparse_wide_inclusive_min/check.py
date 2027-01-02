# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
ORDERS = ("ascending", "descending", "seeded:17")
LANES = ((3, 15, 28), (6, 30), (0, 5, 11, 18, 24, 31), (9,))
OPERANDS = (
    (0x9000000000000011, 0x7000000000000022, 0x1000000000000033),
    (0x3000000000000044, 0x2000000000000055),
    (0x6000000000000066, 0xA000000000000077, 0x5000000000000088,
     0x8000000000000099, 0x70000000000000AA, 0x00000001000000BB),
    (0xD0000000000000CC,),
)
CONTROL_DIFFERENCES = {
    "signed-control": [15, 28, 69, 75, 82, 88, 95],
    "exclusive-control": [3, 15, 28, 38, 62, 64, 75, 95, 105],
}


def records(mode="inclusive"):
    active = {}
    sign_bit = 1 << 63 if mode == "signed-control" else 0
    for block, lanes in enumerate(LANES):
        operands = OPERANDS[block]
        for rank, lane in enumerate(lanes):
            end = rank if mode == "exclusive-control" else rank + 1
            prefix = min(operands[:end], key=lambda word: word ^ sign_bit, default=0)
            active[32 * block + lane] = rank, len(lanes), prefix
    return b"".join(
        ROW.pack(0x527A0000 + i, 0xB10C0000 + i,
                 *active.get(i, (0xFFFFFFFF, 0xFFFFFFFF, 0xD4A0000020000000 + i)))
        for i in range(128)
    )


def main(executable):
    capture_dir = Path(__file__).parent
    expected = (capture_dir / "gb10.bin").read_bytes()
    controls = {
        mode: (capture_dir / f"gb10-{mode}.bin").read_bytes()
        for mode in CONTROL_DIFFERENCES
    }
    if expected != records():
        raise ValueError("Unsigned inclusive GB10 capture differs from the CPU expectation")
    for mode, capture in controls.items():
        if capture != records(mode):
            raise ValueError(f"{mode} GB10 capture differs from the CPU expectation")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        if normal != expected:
            raise ValueError(f"{order}: inclusive prefix, lane mapping or guard mismatch")
        for mode, expected_changes in CONTROL_DIFFERENCES.items():
            output = subprocess.check_output([executable, mode], env=env, timeout=30)
            if output != controls[mode]:
                raise ValueError(f"{order}: {mode} prefix, lane mapping or guard mismatch")
            pairs = zip(ROW.iter_unpack(normal), ROW.iter_unpack(output), strict=True)
            changed = [i for i, (a, b) in enumerate(pairs) if a != b]
            if changed != expected_changes:
                raise ValueError(f"{order}: unexpected {mode} differences {changed}")
        print(f"{order}: all three {len(normal)}-byte records match; signed ordering changes seven "
              "prefixes, exclusive scan changes nine; 116 inactive rows and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
