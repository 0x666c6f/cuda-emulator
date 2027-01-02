# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIQ")
UNSIGNED = (0, 0x7FFFFFFFFFFFFF11, 0x8000000000000022, 0x9000000000000033,
            0, 0x8000000000000055, 0x8000000000000055, 0x9000000000000077)
SIGNED = (0, 0x7FFFFFFFFFFFFF11, 0x7FFFFFFFFFFFFF11, 0x7FFFFFFFFFFFFF11,
          0, 0x8000000000000055, 0x7FFFFFFFFFFFFF66, 0x7FFFFFFFFFFFFF66)
ORDERS = ("ascending", "descending", "seeded:17")


def records(signed_order=False):
    data = bytearray()
    for lane in range(32):
        rank = lane % 4
        if lane < len(UNSIGNED):
            result = (rank, 4, (SIGNED if signed_order else UNSIGNED)[lane])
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
    control = (fixture / "gb10-signed-order-control.bin").read_bytes()
    require_match(expected, records())
    require_match(control, records(signed_order=True))
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        actual = subprocess.check_output([executable], env=env, timeout=30)
        wrong = subprocess.check_output([executable, "signed-order-control"], env=env, timeout=30)
        require_match(actual, expected)
        require_match(wrong, control)
        changes = [i for i, (a, b) in enumerate(zip(ROW.iter_unpack(actual),
                                                  ROW.iter_unpack(wrong), strict=True)) if a != b]
        if changes != [2, 3, 6, 7]:
            raise ValueError(f"{order}: wrong signed-order differences {changes}")
        substitutions = [("signed ordering", lane, ROW.unpack_from(wrong, lane * ROW.size)[4])
                         for lane in changes]
        substitutions.extend([("final operand inclusion", 3, 0xFFFFFFFFFFFF0044),
                              ("final operand inclusion", 7, 0xFFFFFFFFFFFF0088)])
        for label, lane, value in substitutions:
            offset = lane * ROW.size + 16
            try:
                require_match(actual[:offset] + struct.pack("<Q", value) + actual[offset+8:], expected)
            except ValueError:
                continue
            raise AssertionError(f"{order}: accepted {label} at lane {lane}")
        print(f"{order}: both 768-byte streams match; four signed-order and two final-operand substitutions rejected")



if __name__ == "__main__":
    main(sys.argv[1])
