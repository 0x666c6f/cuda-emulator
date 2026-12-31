# SPDX-License-Identifier: Apache-2.0
from itertools import accumulate
from operator import and_, or_
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
ORDERS = ("ascending", "descending", "seeded:17")
LANES = ((0, 31), (2, 6, 11, 17, 25, 30), (13,), (4, 12, 23))
OPERANDS = (
    (0xC000000080000003, 0x8000000180000001),
    (0xF0000000F000000F, 0xE0000000E0000007, 0xC0000000C0000003,
     0x8000000080000001, 0x8000000000000001, 0),
    (0x8000200000000005,),
    (0xC0000000F000000F, 0xC0000000F0000007, 0x40000000E0000003),
)
INCLUSIVE_DIFFERENCES = [0, 31, 34, 38, 43, 49, 57, 62, 77, 100, 108, 119]
OR_DIFFERENCES = [43, 49, 57, 62, 119]


def prefixes(op, operands, exclusive):
    inclusive = tuple(accumulate(operands, op))
    return (0, *inclusive[:-1]) if exclusive else inclusive


def records(op, exclusive=True):
    active = {
        32 * block + lane: (rank, len(lanes), prefix)
        for block, lanes in enumerate(LANES)
        for rank, (lane, prefix) in enumerate(
            zip(lanes, prefixes(op, OPERANDS[block], exclusive), strict=True))
    }
    return b"".join(
        ROW.pack(0x527A0000 + i, 0xB10C0000 + i,
                 *active.get(i, (0xFFFFFFFF, 0xFFFFFFFF, 0xD4A0000020000000 + i)))
        for i in range(128)
    )


def main(executable):
    capture_dir = Path(__file__).parent
    expected = (capture_dir / "gb10.bin").read_bytes()
    if expected != records(and_):
        raise ValueError("GB10 exclusive AND capture differs from the CPU expectation")
    controls = (
        ("inclusive-control", records(and_, exclusive=False), INCLUSIVE_DIFFERENCES),
        ("or-control", records(or_), OR_DIFFERENCES),
    )
    for flag, cpu_reference, _ in controls:
        if (capture_dir / f"gb10-{flag}.bin").read_bytes() != cpu_reference:
            raise ValueError(f"GB10 {flag} capture differs from the CPU expectation")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        if normal != expected:
            raise ValueError(f"{order}: exclusive AND prefix, lane mapping or guard mismatch")
        for flag, _, differences in controls:
            reference = (capture_dir / f"gb10-{flag}.bin").read_bytes()
            control = subprocess.check_output([executable, flag], env=env, timeout=30)
            if control != reference:
                raise ValueError(f"{order}: {flag} prefix, lane mapping or guard mismatch")
            pairs = zip(ROW.iter_unpack(normal), ROW.iter_unpack(control), strict=True)
            changed = [i for i, (a, b) in enumerate(pairs) if a != b]
            if changed != differences:
                raise ValueError(f"{order}: unexpected {flag} differences {changed}")
        print(f"{order}: three {len(normal)}-byte records match; inclusive AND changes 12 prefixes "
              "and OR changes five; compact ranks, 116 inactive rows and 256 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
