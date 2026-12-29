# SPDX-License-Identifier: Apache-2.0
"""Verify the tile-wide scan and detect a restart at the warp boundary."""
import itertools
from pathlib import Path
import struct
import subprocess
import sys

INPUTS = tuple(1 + (3 * i) % 11 for i in range(32)) + tuple(2 + (5 * i + 3) % 13 for i in range(32))
WORDS = struct.Struct("<132I")
FIELDS = tuple(f"{op} lane {i}" for op in ("inclusive", "exclusive") for i in range(64))
FIELDS += ("leading guard", "inclusive atomic", "exclusive atomic", "trailing guard")


def expected(restart=False):
    prefix = list(itertools.accumulate(INPUTS, initial=7))
    inclusive, exclusive = prefix[1:], prefix[:-1]
    if restart:
        second_warp = list(itertools.accumulate(INPUTS[32:], initial=7))
        inclusive[32:] = second_warp[1:]
        exclusive[32:] = second_warp[:-1]
    return WORDS.pack(*inclusive, *exclusive, 0x1234b000, prefix[-1], prefix[-1], 0xabcd0000)


def compare(raw, want):
    if len(raw) != len(want):
        raise ValueError(f"{len(raw)} bytes, expected {len(want)}")
    for field, a, b in zip(FIELDS, WORDS.unpack(raw), WORDS.unpack(want)):
        if a != b:
            raise ValueError(f"{field}: {a} != {b}")


def main(executable, capture=None):
    golden = Path(__file__).with_name("expected.bin").read_bytes()
    compare(golden, expected())
    if capture is not None:
        hardware = Path(capture).read_bytes()
        compare(hardware, golden)
        golden = hardware
        print(f"GB10: all {len(golden)} bytes match the frozen oracle")
    compare(subprocess.check_output([executable], timeout=30), golden)
    faulty = subprocess.check_output([executable, "restart"], timeout=30)
    compare(faulty, expected(restart=True))
    try:
        compare(faulty, golden)
    except ValueError as exc:
        print(f"all {len(golden)} bytes matched; restart rejected at {exc}")
    else:
        raise ValueError("the restarted prefix passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
