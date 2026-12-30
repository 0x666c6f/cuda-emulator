# SPDX-License-Identifier: Apache-2.0
"""Check all per-lane scan returns, both final atomic values and guards."""
import os
from pathlib import Path
import struct
import subprocess
import sys

WIDTH = 8
ROW = struct.Struct("<20I")
FIELDS = tuple(f"{op} lane {i}" for op in ("inclusive", "exclusive") for i in range(WIDTH))
FIELDS += ("leading guard", "inclusive atomic", "exclusive atomic", "trailing guard")
ORDERS = ("ascending", "descending", "seeded:17")


def expected():
    prefix = tuple(7 + n * (n + 1) // 2 for n in range(WIDTH + 1))
    return b"".join(
        ROW.pack(*prefix[1:], *prefix[:-1], 0x1234b000 + i, prefix[-1], prefix[-1], 0xabcd0000 + i)
        for i in range(4)
    )


def compare(raw, want):
    if len(raw) != len(want):
        raise ValueError(f"{len(raw)} bytes, expected {len(want)}")
    for block, (actual, expected_row) in enumerate(zip(ROW.iter_unpack(raw), ROW.iter_unpack(want))):
        for field, a, b in zip(FIELDS, actual, expected_row):
            if a != b:
                raise ValueError(f"block {block} {field}: {a} != {b}")


def main(executable, capture=None):
    golden = Path(__file__).with_name("expected.bin").read_bytes()
    compare(golden, expected())
    if capture is not None:
        hardware = Path(capture).read_bytes()
        compare(hardware, golden)
        golden = hardware
        print(f"GB10: all {len(golden)} bytes match the frozen oracle")
    first = list(ROW.unpack_from(golden))
    first[FIELDS.index("exclusive lane 3")] ^= 1
    wrong = ROW.pack(*first) + golden[ROW.size:]
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        compare(subprocess.check_output([executable], env=env, timeout=30), golden)
        faulty = subprocess.check_output([executable, "wrong-lane"], env=env, timeout=30)
        compare(faulty, wrong)
        try:
            compare(faulty, golden)
        except ValueError as exc:
            print(f"{order}: all {len(golden)} bytes matched; wrong lane rejected at {exc}")
        else:
            raise ValueError("the wrong-lane control passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
