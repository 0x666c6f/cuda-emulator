# SPDX-License-Identifier: Apache-2.0
"""Independent sparse partition oracle from ordered lists of active lanes."""
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys

MASKS = [
    (0x80000037, 0x4a92a549), (0xaaaaaaaa, 0x55555555),
    (0x0f0f0f0f, 0xc30000c3), (0x40000005, 0x80200001),
    (0x84214219, 0x84214219), (0x42428424, 0x42428424),
] + [(1 << i, 1 << ((i + 13) % 32)) for i in range(32)]
OPERATIONS = ("binary", "bool label", "signed label", "wide label", "pointer label")
FIELDS = ("size", "rank", "meta rank", "meta size", "first lane", "last lane", "leader label")
ROW = struct.Struct("<70I")


def partition(lanes, labels, binary):
    buckets = {}
    for lane in lanes:
        buckets.setdefault(labels[lane], []).append(lane)
    ordered = sorted(buckets) if binary else list(buckets)
    return {
        lane: (len(buckets[label]), rank, group, len(buckets), buckets[label][0],
               buckets[label][-1], label & 0xffffffff)
        for group, label in enumerate(ordered)
        for rank, lane in enumerate(buckets[label])
    }


def oracle():
    expected = []
    active = 0
    for case, masks in enumerate(MASKS):
        for mask in masks:
            members = [lane for lane in range(32) if mask & (1 << lane)]
            active += len(members)
            pred = {lane: int(case == 4 or (case != 5 and lane % 4 < 2)) for lane in members}
            tags = {lane: (lane * 7 + 4) % 5 for lane in members}
            signed = {lane: tag * 11 - 23 for lane, tag in tags.items()}
            pointers = {lane: (lane ^ (lane >> 2)) % 3 for lane in members}
            labels = (pred, pred, signed, tags, pointers)
            full = [partition(members, label, i < 2) for i, label in enumerate(labels)]
            chunks = {}
            for start in range(0, len(members), 4):
                group = members[start:start + 4]
                nested = [partition(group, label, i < 2) for i, label in enumerate(labels)]
                for lane in group:
                    chunks[lane] = sum((part[lane] for part in nested), ())
            expected.extend(sum((part[lane] for part in full), ()) + chunks[lane]
                            if lane in chunks else (0,) * 70 for lane in range(32))
    return expected, active


def verify(raw, expected):
    rows = list(ROW.iter_unpack(raw))
    if len(rows) != len(expected):
        raise ValueError(f"{len(rows)} rows, expected {len(expected)}")
    for row, (got, want) in enumerate(zip(rows, expected)):
        if got == want:
            continue
        field = next(i for i, pair in enumerate(zip(got, want)) if pair[0] != pair[1])
        block, thread = divmod(row, 64)
        parent, op = divmod(field // len(FIELDS), len(OPERATIONS))
        raise ValueError(f"case {block}, thread {thread}, parent {parent}, {OPERATIONS[op]} "
                         f"{FIELDS[field % len(FIELDS)]}: {got[field]} != {want[field]}")


def main(executable):
    expected, active = oracle()
    golden = Path(__file__).with_name("sparse-partition-gb10.bin").read_bytes()
    if hashlib.sha256(golden).hexdigest() != "2e09d14113ed805d9f44f1299d835fa5742a88547b4d0709e57b65feed257b43":
        raise ValueError("GB10 capture digest mismatch")
    verify(golden, expected)
    for block, warp in (("ascending", "ascending"), ("descending", "descending"),
                        ("seeded:17", "seeded:17"), ("seeded:17", "interleaved:73")):
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=block, CUDA_EMU_WARP_ORDER=warp)
        raw = subprocess.check_output([executable], env=env, timeout=30)
        verify(raw, expected)
        if raw != golden:
            raise ValueError(f"{block}/{warp}: CPU records differ from GB10")
        bad = subprocess.check_output([executable, "wrong"], env=env, timeout=30)
        try:
            verify(bad, expected)
        except ValueError as exc:
            if str(exc) != "case 0, thread 0, parent 0, binary size: 3 != 4":
                raise
        else:
            raise ValueError("the wrong subgroup passed")
        print(f"{block}/{warp}: {active} active lanes, {len(expected):,} rows and all {len(golden):,} GB10 bytes matched, wrong subgroup rejected")


if __name__ == "__main__":
    main(sys.argv[1])
