# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
PREFIXES = (0x1FFFFFFFD, 0x400000005, 0x800000004, 0xC00000007,
            0x240000001, 0x580000003, 0xB00000006, 0x110000000A)
ORDERS = ("ascending", "descending", "seeded:17")


def records(drop_second_carry=False):
    data = bytearray()
    for lane in range(32):
        if lane < len(PREFIXES):
            value = PREFIXES[lane]
            if drop_second_carry and lane in (2, 3):
                value -= 1 << 32
            result = (lane % 4, 4, value)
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
    control = (fixture / "gb10-drop-second-carry-control.bin").read_bytes()
    require_match(expected, records())
    require_match(control, records(drop_second_carry=True))
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        actual = subprocess.check_output([executable], env=env, timeout=30)
        wrong = subprocess.check_output([executable, "drop-second-carry-control"], env=env, timeout=30)
        require_match(actual, expected)
        require_match(wrong, control)
        changes = [lane for lane, (a, b) in enumerate(zip(
            ROW.iter_unpack(actual), ROW.iter_unpack(wrong), strict=True)) if a != b]
        if changes != [2, 3]:
            raise ValueError(f"{order}: wrong dropped-carry differences {changes}")
        for lane in changes:
            offset = lane * ROW.size + 16
            try:
                require_match(actual[:offset] + wrong[offset:offset+8] + actual[offset+8:], expected)
            except ValueError:
                continue
            raise AssertionError(f"{order}: accepted dropped carry at lane {lane}")
        print(f"{order}: both 768-byte streams match and both dropped-carry substitutions were rejected")


if __name__ == "__main__":
    main(sys.argv[1])
