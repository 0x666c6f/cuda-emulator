# SPDX-License-Identifier: Apache-2.0
import functools
import operator
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
OPERANDS = (0xF000000F0000000F, 0x7000000700000007, 0x3000000300000003, 0x1000000100000001,
            0xE00000F0000000F0, 0xC000007000000070, 0x8000003000000030, 0x8000001000000010)
ORDERS = ("ascending", "descending", "seeded:17")


def records(cross_tile=False):
    data = bytearray()
    for lane in range(32):
        rank = lane % 4
        if lane < len(OPERANDS):
            first = 0 if cross_tile else lane - rank
            prior = OPERANDS[first:lane]
            result = (rank, 4, functools.reduce(operator.and_, prior) if prior else 0)
        else:
            result = (0xFFFFFFFF, 0xFFFFFFFF, 0xD4A0000020000000 + lane)
        data.extend(ROW.pack(0x527A0000 + lane, 0xB10C0000 + lane, *result))
    return bytes(data)


def require_match(actual, expected):
    if actual != expected:
        raise ValueError("tile prefix, local rank or guard mismatch")


def main(executable):
    fixture = Path(__file__).resolve().parent
    expected = (fixture / "gb10.bin").read_bytes()
    control = (fixture / "gb10-cross-tile-control.bin").read_bytes()
    require_match(expected, records())
    require_match(control, records(cross_tile=True))
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        actual = subprocess.check_output([executable], env=env, timeout=30)
        wrong = subprocess.check_output([executable, "cross-tile-control"], env=env, timeout=30)
        require_match(actual, expected)
        require_match(wrong, control)
        changes = [i for i, (a, b) in enumerate(zip(ROW.iter_unpack(actual),
                                                  ROW.iter_unpack(wrong), strict=True)) if a != b]
        if changes != [4, 5, 6, 7]:
            raise ValueError(f"{order}: wrong cross-tile differences {changes}")
        for lane in changes:
            offset = lane * ROW.size + 16
            try:
                require_match(actual[:offset] + wrong[offset:offset+8] + actual[offset+8:], expected)
            except ValueError:
                continue
            raise AssertionError(f"{order}: accepted cross-tile prefix at lane {lane}")
        print(f"{order}: both 768-byte records match; four cross-tile substitutions rejected")


if __name__ == "__main__":
    main(sys.argv[1])
