# SPDX-License-Identifier: Apache-2.0
"""Check sparse compact-rank prefixes, inactive guards and the widened carry."""
import itertools
import os
from pathlib import Path
import struct
import subprocess
import sys

MASKS = (0x80080824, 0x81420849, 0x40000002, 1 << 29)
INPUTS = (
    (0xFFFFFFFD, 2, 1, 0xFFFFFFFF, 2),
    (0x80000000, 0x80000000, 0xFFFFFFFF, 1, 0, 7, 0xFFFFFFFF, 9),
    (0xFFFFFFFF, 1),
    (0xFFFFFFFF,),
)
LANES = 32
ORDERS = ("ascending", "descending", "seeded:17")
ROW = struct.Struct("<2I2Q")
FIELDS = ("rank", "size", "inclusive", "exclusive")
GUARD = (0xFFFFFFFF, 0xFFFFFFFF, 0xDEADCAFEFEEDFACE, 0xDEADCAFEFEEDFACE)


def expected(widened=False):
    packed = []
    for mask, values in zip(MASKS, INPUTS):
        assert mask.bit_count() == len(values)
        prefix = list(itertools.accumulate(values, initial=0))
        if not widened:
            prefix = [total & 0xFFFFFFFF for total in prefix]
        rank = 0
        for lane in range(LANES):
            if mask & (1 << lane):
                packed.append(ROW.pack(rank, len(values), prefix[rank + 1], prefix[rank]))
                rank += 1
            else:
                packed.append(ROW.pack(*GUARD))
    return b"".join(packed)


def compare(raw, want):
    if len(raw) != len(want):
        raise ValueError(f"{len(raw)} bytes, expected {len(want)}")
    for row, (actual, expected_row) in enumerate(zip(ROW.iter_unpack(raw), ROW.iter_unpack(want))):
        for field, a, b in zip(FIELDS, actual, expected_row):
            if a != b:
                block, lane = divmod(row, LANES)
                raise ValueError(f"case {block} lane {lane} {field}: {a:#x} != {b:#x}")


def main(executable, capture):
    golden = Path(__file__).with_name("expected.bin").read_bytes()
    compare(golden, expected())
    hardware = Path(capture).read_bytes()
    compare(hardware, golden)
    print(f"GB10: all {len(hardware)} bytes match the frozen oracle")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        compare(subprocess.check_output([executable], env=env, timeout=30), hardware)
        faulty = subprocess.check_output([executable, "wide-carry"], env=env, timeout=30)
        compare(faulty, expected(widened=True))
        try:
            compare(faulty, hardware)
        except ValueError as exc:
            print(f"{order}: all {len(golden)} bytes matched; widened carry rejected at {exc}")
        else:
            raise ValueError("the widened carry passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
