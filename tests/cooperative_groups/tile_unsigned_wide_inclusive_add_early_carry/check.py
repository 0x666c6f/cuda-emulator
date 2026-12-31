# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
OPERANDS = (0x1FFFFFFFE, 0x200000005, 0x300000020, 0x100000004,
            0x240000001, 0x340000002, 0x580000003, 0x600000004)
ORDERS = ("ascending", "descending", "seeded:17")


def records(mode="isolated"):
    data = bytearray()
    for lane in range(32):
        rank = lane % 4
        if lane < len(OPERANDS):
            first = 0 if mode == "cross-tile-control" else lane - rank
            prefix = sum(OPERANDS[first:lane + 1]) & 0xFFFFFFFFFFFFFFFF
            if mode == "zero-tile-start-control" and rank == 0:
                prefix = 0
            result = (rank, 4, prefix)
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
    require_match(expected, records())
    controls = {"zero-tile-start-control": [0, 4], "cross-tile-control": [4, 5, 6, 7]}
    control_captures = {mode: (fixture / f"gb10-{mode}.bin").read_bytes() for mode in controls}
    for mode, capture in control_captures.items():
        require_match(capture, records(mode))
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        actual = subprocess.check_output([executable], env=env, timeout=30)
        require_match(actual, expected)
        for mode, affected in controls.items():
            wrong = subprocess.check_output([executable, mode], env=env, timeout=30)
            require_match(wrong, control_captures[mode])
            changes = [i for i, (a, b) in enumerate(zip(ROW.iter_unpack(actual),
                                                      ROW.iter_unpack(wrong), strict=True)) if a != b]
            if changes != affected:
                raise ValueError(f"{order}: wrong {mode} differences {changes}")
            for lane in changes:
                offset = lane * ROW.size + 16
                try:
                    require_match(actual[:offset] + wrong[offset:offset+8] + actual[offset+8:], expected)
                except ValueError:
                    continue
                raise AssertionError(f"{order}: accepted {mode} prefix at lane {lane}")
        print(f"{order}: three 768-byte records match; two zero-start and four cross-tile substitutions rejected")


if __name__ == "__main__":
    main(sys.argv[1])
