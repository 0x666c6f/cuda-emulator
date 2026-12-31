# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
PREFIXES = (0, 0x1FFFFFFFD, 0x400000005, 0x800000004,
            0, 0x4FFFFFFFD, 0x700000006, 0x800000008)
CONTROLS = {
    "drop-second-carry-control": 0x700000004,
    "include-last-operand-control": 0xC00000007,
}
ORDERS = ("ascending", "descending", "seeded:17")


def records(mode=None):
    data = bytearray()
    for lane in range(32):
        if lane < len(PREFIXES):
            value = CONTROLS[mode] if mode is not None and lane == 3 else PREFIXES[lane]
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
    require_match(expected, records())
    controls = {mode: (fixture / f"gb10-{mode}.bin").read_bytes() for mode in CONTROLS}
    for mode, capture in controls.items():
        require_match(capture, records(mode))
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        actual = subprocess.check_output([executable], env=env, timeout=30)
        require_match(actual, expected)
        for mode in CONTROLS:
            wrong = subprocess.check_output([executable, mode], env=env, timeout=30)
            require_match(wrong, controls[mode])
            try:
                require_match(wrong, expected)
            except ValueError:
                continue
            raise AssertionError(f"{order}: accepted {mode}")
        print(f"{order}: three 768-byte streams matched and both rank-three controls were rejected")


if __name__ == "__main__":
    main(sys.argv[1])
