# SPDX-License-Identifier: Apache-2.0
"""Verify unsigned scans and expose a retained carry above bit 31."""
import itertools
import os
from pathlib import Path
import struct
import subprocess
import sys

INPUTS = (
    (0xFFFFFFFD, 2, 1, 0, 7, 0xFFFFFFFF, 1, 9),
    (0x80000000, 0x80000000, 0xFFFFFFFF, 1, 2, 0, 0xFFFFFFFF, 17),
    (0, 1, 3, 5, 0x7FFFFFFF, 0x7FFFFFFF, 0xFFFFFFFF, 0xFFFFFFF0),
    (1, 2, 4, 8, 16, 32, 64, 0xFFFFFF81),
)
WIDTH = 8
ORDERS = ("ascending", "descending", "seeded:17")
ROW = struct.Struct("<2Q")


def expected(widened=False):
    packed = []
    for values in INPUTS:
        prefix = list(itertools.accumulate(values, initial=0))
        if not widened:
            prefix = [total & 0xFFFFFFFF for total in prefix]
        packed.extend(ROW.pack(inc, exc) for inc, exc in zip(prefix[1:], prefix))
    return b"".join(packed)


def compare(raw, want):
    if len(raw) != len(want):
        raise ValueError(f"{len(raw)} bytes, expected {len(want)}")
    for row, (actual, expected_row) in enumerate(zip(ROW.iter_unpack(raw), ROW.iter_unpack(want))):
        for field, a, b in zip(("inclusive", "exclusive"), actual, expected_row):
            if a != b:
                block, lane = divmod(row, WIDTH)
                raise ValueError(f"case {block} lane {lane} {field}: {a:#x} != {b:#x}")


def main(executable, capture=None):
    golden = Path(__file__).with_name("expected.bin").read_bytes()
    compare(golden, expected())
    if capture is not None:
        hardware = Path(capture).read_bytes()
        compare(hardware, golden)
        golden = hardware
        print(f"GB10: all {len(golden)} bytes match the frozen oracle")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        compare(subprocess.check_output([executable], env=env, timeout=30), golden)
        faulty = subprocess.check_output([executable, "wide-carry"], env=env, timeout=30)
        compare(faulty, expected(widened=True))
        try:
            compare(faulty, golden)
        except ValueError as exc:
            print(f"{order}: all {len(golden)} bytes matched; widened carry rejected at {exc}")
        else:
            raise ValueError("the widened carry passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
