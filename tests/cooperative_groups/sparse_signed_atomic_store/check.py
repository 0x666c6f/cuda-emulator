# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IiII")
FIELDS = ("before", "destination", "alternate", "after")
ORDERS = ("ascending", "descending", "seeded:17")

# Group sums are -3, -6, -31 and 13. Initial destinations are 7 through 10.
EXPECTED = (
    (0x13570000, -3, 0x24680000, 0xABCD0000),
    (0x13570001, -6, 0x24680001, 0xABCD0001),
    (0x13570002, -31, 0x24680002, 0xABCD0002),
    (0x13570003, 13, 0x24680003, 0xABCD0003),
)
UPDATE_INSTEAD = (
    (0x13570000, 4, 0x24680000, 0xABCD0000),
    (0x13570001, 2, 0x24680001, 0xABCD0001),
    (0x13570002, -22, 0x24680002, 0xABCD0002),
    (0x13570003, 23, 0x24680003, 0xABCD0003),
)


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
    hardware_control = Path(control_capture).read_bytes()
    for name, raw, expected in (
        ("GB10", hardware, EXPECTED),
        ("GB10 control", hardware_control, UPDATE_INSTEAD),
    ):
        mismatches = differences(raw, expected)
        if mismatches:
            raise ValueError(f"{name}: {mismatches}")
    print(f"GB10: both {len(hardware)}-byte captures match the frozen results")

    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        mismatches = differences(normal, EXPECTED)
        if mismatches or normal != hardware:
            raise ValueError(f"{order}: {mismatches}")
        faulty = subprocess.check_output([executable, "update-instead"], env=env, timeout=30)
        if faulty != hardware_control or differences(faulty, UPDATE_INSTEAD):
            raise ValueError(f"{order}: update-instead control changed unexpected words")
        if differences(faulty, EXPECTED) != [
            (0, "destination", 4, -3),
            (1, "destination", 2, -6),
            (2, "destination", -22, -31),
            (3, "destination", 23, 13),
        ]:
            raise ValueError(f"{order}: failed to detect an update in place of a store")
        print(f"{order}: all {len(normal)} bytes matched; update substitution rejected at all four destinations")


if __name__ == "__main__":
    main(*sys.argv[1:])
