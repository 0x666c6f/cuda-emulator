# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
OPERANDS = (0x3FFFFFFFE, 0x200000005, 0x100000007, 0x1FFFFFFF2,
            0x4FFFFFFFD, 0x200000009, 0x100000002, 0x100000010)
ORDERS = ("ascending", "descending", "seeded:17")


def records(mode="isolated"):
    data = bytearray()
    for lane in range(32):
        rank = lane % 4
        if lane < len(OPERANDS):
            first = 0 if mode == "cross-tile-control" else lane - rank
            prior = OPERANDS[first:lane]
            if mode == "dropped-carry-control":
                low = sum(value & 0xFFFFFFFF for value in prior) & 0xFFFFFFFF
                high = sum(value >> 32 for value in prior) & 0xFFFFFFFF
                prefix = (high << 32) | low
            else:
                prefix = sum(prior) & 0xFFFFFFFFFFFFFFFF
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
    controls = {"dropped-carry-control": [2, 3, 6, 7], "cross-tile-control": [4, 5, 6, 7]}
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
        print(f"{order}: three 768-byte records match; four dropped-carry and four cross-tile substitutions rejected")


if __name__ == "__main__":
    main(sys.argv[1])
