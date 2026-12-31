# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<4I")
FIELDS = ("before", "destination", "alternate", "after")
ORDERS = ("ascending", "descending", "seeded:17")

EXPECTED = (
    (0x53170000, 0xF0012345, 0x64280000, 0xBCDA0000),
    (0x53170001, 0xF0000000, 0x64280001, 0xBCDA0001),
    (0x53170002, 0x90000007, 0x64280002, 0xBCDA0002),
    (0x53170003, 0x80000001, 0x64280003, 0xBCDA0003),
)
SIGNED_ORDER = (
    (0x53170000, 0x7FFFFFFF, 0x64280000, 0xBCDA0000),
    (0x53170001, 0x00000032, 0x64280001, 0xBCDA0001),
    (0x53170002, 0x90000007, 0x64280002, 0xBCDA0002),
    (0x53170003, 0x7FFFFFFF, 0x64280003, 0xBCDA0003),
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
        ("GB10 control", hardware_control, SIGNED_ORDER),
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
        faulty = subprocess.check_output([executable, "signed-order"], env=env, timeout=30)
        if faulty != hardware_control or differences(faulty, SIGNED_ORDER):
            raise ValueError(f"{order}: signed-order control changed unexpected words")
        if differences(faulty, EXPECTED) != [
            (0, "destination", 0x7FFFFFFF, 0xF0012345),
            (1, "destination", 0x00000032, 0xF0000000),
            (3, "destination", 0x7FFFFFFF, 0x80000001),
        ]:
            raise ValueError(f"{order}: failed to detect signed ordering in place of unsigned ordering")
        print(f"{order}: all {len(normal)} bytes matched; signed-order substitution rejected at three destinations")


if __name__ == "__main__":
    main(*sys.argv[1:])
