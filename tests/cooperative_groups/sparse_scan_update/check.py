# SPDX-License-Identifier: Apache-2.0
"""Check sparse scan results in physical rows with compact group ranks."""
import os
from pathlib import Path
import struct
import subprocess
import sys

MASKS = (0x80080824, 0xAAAAAAAA, 1 << 29, 0x41010010)
LANES = 32
SEED = 7
GUARD = 0xDEADBEEF
ROW = struct.Struct("<7I")
FIELDS = ("size", "rank", "leader", "inclusive", "exclusive", "inclusive atomic", "exclusive atomic")
ORDERS = ("ascending", "descending", "seeded:17")


def expected(wrong_rank=False):
    packed = []
    for mask in MASKS:
        members = [lane for lane in range(LANES) if mask & (1 << lane)]
        total = SEED + sum((lane if wrong_rank else rank) + 1 for rank, lane in enumerate(members))
        running = SEED
        rank = 0
        for lane in range(LANES):
            if not mask & (1 << lane):
                packed.append(ROW.pack(*([GUARD] * 5), SEED, SEED))
                continue
            used_rank = lane if wrong_rank else rank
            atomic = total if rank == 0 else SEED
            previous = running
            running += used_rank + 1
            packed.append(ROW.pack(len(members), used_rank, members[0], running, previous, atomic, atomic))
            rank += 1
        assert running == total
    return b"".join(packed)


def compare(raw, want):
    if len(raw) != len(want):
        raise ValueError(f"{len(raw)} bytes, expected {len(want)}")
    for row, (actual, expected_row) in enumerate(zip(ROW.iter_unpack(raw), ROW.iter_unpack(want))):
        for field, a, b in zip(FIELDS, actual, expected_row):
            if a != b:
                block, lane = divmod(row, LANES)
                raise ValueError(f"block {block} lane {lane} {field}: {a} != {b}")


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
        faulty = subprocess.check_output([executable, "physical-rank"], env=env, timeout=30)
        compare(faulty, expected(wrong_rank=True))
        try:
            compare(faulty, golden)
        except ValueError as exc:
            print(f"{order}: all {len(golden)} bytes matched; physical rank rejected at {exc}")
        else:
            raise ValueError("the physical-rank control passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
