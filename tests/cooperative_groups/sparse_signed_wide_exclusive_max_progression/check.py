# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIq")
LANES = (2, 7, 15, 23, 31)
OPERANDS = (-0x200000009, -0x200000003, 0x100000005, -0x300000001, 0x400000003)
MASK = (1 << 64) - 1
INACTIVE = 0xD4A0000020000000 - (1 << 64)
ORDERS = ("ascending", "descending", "seeded:17")


def records(mode="signed-exclusive"):
    key = (lambda value: value & MASK) if mode == "unsigned-control" else (lambda value: value)
    values = {lane: (rank, 5, max(OPERANDS[:rank + (mode == "inclusive-control")], key=key, default=0))
              for rank, lane in enumerate(LANES)}
    return b"".join(ROW.pack(0x527A0000 + lane, 0xB10C0000 + lane,
                            *values.get(lane, (0xFFFFFFFF, 0xFFFFFFFF, INACTIVE + lane)))
                    for lane in range(32))


def require_match(actual, expected):
    if actual != expected:
        raise ValueError("maximum prefix, rank or guard mismatch")


def require_rejection(actual, expected):
    try:
        require_match(actual, expected)
    except ValueError:
        return
    raise AssertionError("checker accepted a substituted record")


def main(executable):
    fixture = Path(__file__).resolve().parent
    expected = (fixture / "gb10.bin").read_bytes()
    require_match(expected, records())
    controls = {"unsigned-control": [23, 31], "inclusive-control": [2, 7, 15, 31]}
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
            changes = [lane for lane, (a, b) in enumerate(zip(ROW.iter_unpack(actual),
                                                             ROW.iter_unpack(wrong), strict=True)) if a != b]
            if changes != affected:
                raise ValueError(f"{order}: wrong {mode} differences {changes}")
            for lane in changes:
                offset = lane * ROW.size + 16
                require_rejection(actual[:offset] + wrong[offset:offset + 8] + actual[offset + 8:], expected)
        for lane in (0, LANES[-1]):
            for offset in (lane * ROW.size, lane * ROW.size + 4):
                damaged = bytearray(actual)
                damaged[offset] ^= 1
                require_rejection(damaged, expected)
        print(f"{order}: all three 768-byte records match; two unsigned and four inclusive prefixes rejected; four guard corruptions rejected")


if __name__ == "__main__":
    main(sys.argv[1])
