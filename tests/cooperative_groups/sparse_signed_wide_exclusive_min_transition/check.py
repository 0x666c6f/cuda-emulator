# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIq")
LANES = (3, 10, 22, 30)
OPERANDS = (0x200000055, -0x1FFFFFFAB, 0x100000055, -0x2FFFFFFAB)
MASK = (1 << 64) - 1
INACTIVE = 0xD4A0000020000000 - (1 << 64)
ORDERS = ("ascending", "descending", "seeded:17")


def records(unsigned_order=False):
    key = (lambda value: value & MASK) if unsigned_order else (lambda value: value)
    values = {lane: (rank, 4, min(OPERANDS[:rank], key=key, default=0))
              for rank, lane in enumerate(LANES)}
    return b"".join(ROW.pack(0x527A0000 + lane, 0xB10C0000 + lane,
                            *values.get(lane, (0xFFFFFFFF, 0xFFFFFFFF, INACTIVE + lane)))
                    for lane in range(32))


def require_match(actual, expected):
    if actual != expected:
        raise ValueError("minimum prefix, rank or guard mismatch")


def require_rejection(actual, expected):
    try:
        require_match(actual, expected)
    except ValueError:
        return
    raise AssertionError("checker accepted a substituted record")


def main(executable):
    fixture = Path(__file__).resolve().parent
    expected = (fixture / "gb10.bin").read_bytes()
    control = (fixture / "gb10-unsigned-control.bin").read_bytes()
    require_match(expected, records())
    require_match(control, records(unsigned_order=True))
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        actual = subprocess.check_output([executable], env=env, timeout=30)
        wrong = subprocess.check_output([executable, "unsigned-control"], env=env, timeout=30)
        require_match(actual, expected)
        require_match(wrong, control)
        changes = [lane for lane, (a, b) in enumerate(zip(ROW.iter_unpack(actual),
                                                         ROW.iter_unpack(wrong), strict=True)) if a != b]
        if changes != [22, 30]:
            raise ValueError(f"{order}: wrong unsigned-order differences {changes}")
        for lane in changes:
            offset = lane * ROW.size + 16
            require_rejection(actual[:offset] + wrong[offset:offset + 8] + actual[offset + 8:], expected)
        for lane in (0, LANES[-1]):
            for offset in (lane * ROW.size, lane * ROW.size + 4):
                damaged = bytearray(actual)
                damaged[offset] ^= 1
                require_rejection(damaged, expected)
        print(f"{order}: both 768-byte records match; two unsigned prefixes and four guard corruptions rejected")


if __name__ == "__main__":
    main(sys.argv[1])
