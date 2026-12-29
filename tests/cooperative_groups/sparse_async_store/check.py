# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<4I")
FIELDS = ("before", "destination", "neighbor", "after")
ORDERS = ("ascending", "descending", "seeded:17")

# Active lanes give 1+4+6+9+32, 2+31, 30, and (2**32-1)+1 modulo 2**32.
EXPECTED = (
    (0x13570000, 52, 0x24680000, 0xABCD0000),
    (0x13570001, 33, 0x24680001, 0xABCD0001),
    (0x13570002, 30, 0x24680002, 0xABCD0002),
    (0x13570003, 0, 0x24680003, 0xABCD0003),
)
WRONG_DESTINATION = ((0x13570000, 7, 52, 0xABCD0000), *EXPECTED[1:])


def differences(raw, expected):
    if len(raw) != ROW.size * len(expected):
        raise ValueError(f"{len(raw)} bytes, expected {ROW.size * len(expected)}")
    return [
        (block, field, actual, wanted)
        for block, (row, want) in enumerate(zip(ROW.iter_unpack(raw), expected))
        for field, actual, wanted in zip(FIELDS, row, want)
        if actual != wanted
    ]


def main(executable, capture, control_capture):
    hardware = Path(capture).read_bytes()
    control = Path(control_capture).read_bytes()
    for name, raw, expected in (
        ("GB10", hardware, EXPECTED),
        ("GB10 control", control, WRONG_DESTINATION),
    ):
        mismatches = differences(raw, expected)
        if mismatches:
            raise ValueError(f"{name}: {mismatches}")

    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        mismatches = differences(normal, EXPECTED)
        if mismatches or normal != hardware:
            raise ValueError(f"{order}: {mismatches}")
        faulty = subprocess.check_output([executable, "wrong-destination"], env=env, timeout=30)
        if faulty != control or differences(faulty, WRONG_DESTINATION):
            raise ValueError(f"{order}: wrong-destination control changed unexpected words")
        if differences(faulty, EXPECTED) != [
            (0, "destination", 7, 52), (0, "neighbor", 52, 0x24680000)
        ]:
            raise ValueError(f"{order}: failed to detect wrong destination")
        print(f"{order}: all {len(normal)} bytes matched; wrong destination and neighbor write detected")


if __name__ == "__main__":
    main(*sys.argv[1:])
