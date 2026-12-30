# SPDX-License-Identifier: Apache-2.0
from itertools import product
from math import prod
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys

SHAPES = (((3, 2, 4), (32, 1, 1)), ((2, 5, 1), (64, 1, 1)),
          ((1, 3, 2), (96, 1, 1)), ((7, 1, 1), (32, 1, 1)))
RECORD = struct.Struct("<21Q")
FIELDS = ("validity", "size", "num_threads", "num_blocks", "block_rank", "thread_rank",
          "group_dim.x", "group_dim.y", "group_dim.z", "dim_blocks.x", "dim_blocks.y",
          "dim_blocks.z", "dim_threads.x", "dim_threads.y", "dim_threads.z", "block_index.x",
          "block_index.y", "block_index.z", "thread_index.x", "thread_index.y", "thread_index.z")


def coordinates(dims):
    return [(x, y, z) for z, y, x in product(*(range(d) for d in reversed(dims)))]


def expected_rows():
    for shape, (grid, block) in enumerate(SHAPES):
        dims = tuple(g * b for g, b in zip(grid, block))
        blocks = coordinates(grid)
        lanes = coordinates(block)
        block_ids = {coord: i for i, coord in enumerate(blocks)}
        lane_ids = {coord: i for i, coord in enumerate(lanes)}
        for point in coordinates(dims):
            block_index = tuple(p // b for p, b in zip(point, block))
            local_index = tuple(p % b for p, b in zip(point, block))
            brank = block_ids[block_index]
            rank = brank * len(lanes) + lane_ids[local_index]
            yield shape, point, (0, prod(dims), prod(dims), len(blocks), brank, rank,
                                 *grid, *grid, *dims, *block_index, *point)


EXPECTED = tuple(expected_rows())


def verify(raw):
    if len(raw) != len(EXPECTED) * RECORD.size:
        raise ValueError(f"wrong record count ({len(raw)} bytes)")
    for (shape, point, want), got in zip(EXPECTED, RECORD.iter_unpack(raw)):
        for field, a, b in zip(FIELDS, got, want):
            if a != b:
                raise ValueError(f"{field} at shape {shape}, coordinate {point}: got {a}, expected {b}")


def main(normal, valid_fault, rank_fault):
    golden = Path(__file__).with_name("grid-query-gb10.bin").read_bytes()
    if hashlib.sha256(golden).hexdigest() != "89b40591cada8b3c2113e0f139cb017e79941d68f3b2440b1815594582f2f871":
        raise ValueError("GB10 capture digest mismatch")
    verify(golden)
    print(f"GB10: {len(EXPECTED):,} invalid ordinary-launch handles and their static metadata passed")
    for order in ("ascending", "descending", "seeded:17"):
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)

        def run(exe):
            return subprocess.check_output([exe], env=env, timeout=30)

        raw = run(normal)
        verify(raw)
        if raw != golden:
            raise ValueError(f"{order}: raw records differ from GB10")
        for exe, field in ((valid_fault, "validity"), (rank_fault, "thread_rank")):
            try:
                verify(run(exe))
            except ValueError as exc:
                if not str(exc).startswith(field + " at shape 0,"):
                    raise
                print(f"{order}: caught {exc}")
            else:
                raise ValueError(f"missed {field} control")
        print(f"{order}: {len(EXPECTED):,} threads across {len(SHAPES)} ordinary grid launches matched all {len(raw):,} GB10 bytes")


if __name__ == "__main__":
    main(*sys.argv[1:])
