# SPDX-License-Identifier: Apache-2.0
"""Check sparse group membership and defined shared-memory visibility."""
import hashlib
import os
import struct
import subprocess
import sys
from pathlib import Path

MASKS = [
    (0x80000021, 0x40000112), (0xaaaaaaaa, 0x55555555),
    (0x0f0f0f0f, 0xc30000c3), (0x40000005, 0x80200001),
    (0x80000001, 0x40000002), (0x7fffffff, 0xfffffffe),
] + [(1 << i, 1 << ((i + 13) % 32)) for i in range(32)]
ROW = struct.Struct("<8I")
FIELDS = ("size", "rank", "next lane", "previous lane",
          "first next word", "first previous word", "second next word", "second previous word")
SCHEDULES = (("ascending", "ascending"), ("descending", "descending"),
             ("seeded:17", "seeded:17"), ("seeded:17", "interleaved:73"))


def oracle():
    rows = []
    active = 0
    for scenario, masks in enumerate(MASKS):
        for warp, mask in enumerate(masks):
            members = [lane for lane in range(32) if mask & (1 << lane)]
            active += len(members)
            for lane in range(32):
                if lane not in members:
                    rows.append((0,) * len(FIELDS))
                    continue
                rank = members.index(lane)
                peers = (members[(rank + 1) % len(members)], members[rank - 1])
                words = tuple(tag | scenario << 8 | warp << 5 | peer
                              for tag in (0x51000000, 0x52000000) for peer in peers)
                rows.append((len(members), rank, *peers, *words))
    return rows, active


def verify(raw, expected):
    rows = list(ROW.iter_unpack(raw))
    if len(rows) != len(expected):
        raise ValueError(f"{len(rows)} rows, expected {len(expected)}")
    for row, (got, want) in enumerate(zip(rows, expected)):
        if got == want:
            continue
        field = next(i for i, words in enumerate(zip(got, want)) if words[0] != words[1])
        block, thread = divmod(row, 64)
        raise ValueError(f"case {block}, thread {thread}, {FIELDS[field]}: {got[field]:08x} != {want[field]:08x}")


def check_stale(raw, expected):
    try:
        verify(raw, expected)
    except ValueError as exc:
        if str(exc) != "case 0, thread 0, second next word: 51000005 != 52000005":
            raise
    else:
        raise ValueError("the stale result passed")


def main(executable):
    expected, active = oracle()
    golden = Path(__file__).with_name("sparse-sync-gb10.bin").read_bytes()
    if hashlib.sha256(golden).hexdigest() != "48058e5c2f0c8948c3cd72e8e9eda6f60116f0de4cf6ccf843cc3fe45da5985f":
        raise ValueError("GB10 capture digest mismatch")
    verify(golden, expected)

    altered = bytearray(golden)
    first_row = list(ROW.unpack_from(golden))
    first_row[FIELDS.index("second next word")] = first_row[FIELDS.index("first next word")]
    ROW.pack_into(altered, 0, *first_row)
    check_stale(altered, expected)
    print("GB10 capture stale-word control rejected")

    for block, warp in SCHEDULES:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=block, CUDA_EMU_WARP_ORDER=warp)
        raw = subprocess.check_output([executable], env=env, timeout=30)
        verify(raw, expected)
        if raw != golden:
            raise ValueError(f"{block}/{warp}: CPU records differ from GB10")
        stale = subprocess.check_output([executable, "stale"], env=env, timeout=30)
        check_stale(stale, expected)
        print(f"{block}/{warp}: {active} active lanes, {len(expected):,} rows and "
              f"all {len(golden):,} GB10 bytes matched, stale result rejected")


if __name__ == "__main__":
    main(sys.argv[1])
