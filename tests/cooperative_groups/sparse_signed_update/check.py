# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IiII")
FIELDS = ("before", "destination", "alternate", "after")
ORDERS = ("ascending", "descending", "seeded:17")

# Group sums are -1, 4, -23 and -3. Initial destinations are 11 through 14.
EXPECTED = (
    (0x53170000, 10, 0x64280000, 0xBCDA0000),
    (0x53170001, 16, 0x64280001, 0xBCDA0001),
    (0x53170002, -10, 0x64280002, 0xBCDA0002),
    (0x53170003, 11, 0x64280003, 0xBCDA0003),
)
STORE_INSTEAD = (
    (0x53170000, -1, 0x64280000, 0xBCDA0000),
    (0x53170001, 4, 0x64280001, 0xBCDA0001),
    (0x53170002, -23, 0x64280002, 0xBCDA0002),
    (0x53170003, -3, 0x64280003, 0xBCDA0003),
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
        ("GB10 control", hardware_control, STORE_INSTEAD),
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
        faulty = subprocess.check_output([executable, "store-instead"], env=env, timeout=30)
        if faulty != hardware_control or differences(faulty, STORE_INSTEAD):
            raise ValueError(f"{order}: store-instead control changed unexpected words")
        if differences(faulty, EXPECTED) != [
            (0, "destination", -1, 10),
            (1, "destination", 4, 16),
            (2, "destination", -23, -10),
            (3, "destination", -3, 11),
        ]:
            raise ValueError(f"{order}: failed to detect a store in place of an update")
        print(f"{order}: all {len(normal)} bytes matched; store substitution rejected at all four destinations")


if __name__ == "__main__":
    main(*sys.argv[1:])
