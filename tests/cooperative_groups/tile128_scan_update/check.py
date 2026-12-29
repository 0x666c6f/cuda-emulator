# SPDX-License-Identifier: Apache-2.0
"""Check both tile-wide scans, independent atomic destinations and guards."""
import itertools
from pathlib import Path
import struct
import subprocess
import sys

WIDTH = 128
ROW = struct.Struct("<260I")
FIELDS = tuple(f"{op} lane {i}" for op in ("inclusive", "exclusive") for i in range(WIDTH))
FIELDS += ("leading guard", "inclusive atomic", "exclusive atomic", "trailing guard")
INCLUSIVE_SEEDS = (7, 101)
EXCLUSIVE_SEEDS = (13, 211)


def inputs(tile):
    modulus = (11, 17)[tile]
    return [1 + (5 * lane + 3 * (lane // 32) + 7 * tile) % modulus for lane in range(WIDTH)]


def expected(wrong_destination=False):
    scans = []
    final_exclusive = list(EXCLUSIVE_SEEDS)
    for tile in range(2):
        values = inputs(tile)
        inclusive = list(itertools.accumulate(values, initial=INCLUSIVE_SEEDS[tile]))
        destination = 0 if wrong_destination and tile == 1 else tile
        exclusive = list(itertools.accumulate(values, initial=final_exclusive[destination]))
        final_exclusive[destination] = exclusive[-1]
        scans.append((inclusive, exclusive))
    return b"".join(
        ROW.pack(*inc[1:], *exc[:-1], 0x1234b000 + tile, inc[-1], final_exclusive[tile], 0xabcd0000 + tile)
        for tile, (inc, exc) in enumerate(scans)
    )


def compare(raw, want):
    if len(raw) != len(want):
        raise ValueError(f"{len(raw)} bytes, expected {len(want)}")
    for tile, (actual, expected_row) in enumerate(zip(ROW.iter_unpack(raw), ROW.iter_unpack(want))):
        for field, a, b in zip(FIELDS, actual, expected_row):
            if a != b:
                raise ValueError(f"tile {tile} {field}: {a} != {b}")


def main(executable, capture=None):
    golden = Path(__file__).with_name("expected.bin").read_bytes()
    compare(golden, expected())
    if capture is not None:
        hardware = Path(capture).read_bytes()
        compare(hardware, golden)
        golden = hardware
        print(f"GB10: all {len(golden)} bytes match the frozen oracle")
    compare(subprocess.check_output([executable], timeout=30), golden)
    faulty = subprocess.check_output([executable, "wrong-destination"], timeout=30)
    compare(faulty, expected(wrong_destination=True))
    try:
        compare(faulty, golden)
    except ValueError as exc:
        print(f"all {len(golden)} bytes matched; wrong destination rejected at {exc}")
    else:
        raise ValueError("the wrong destination passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
