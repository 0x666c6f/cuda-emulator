# SPDX-License-Identifier: Apache-2.0
"""Check all coordinates, block ranks and shared-memory exchanges."""
import hashlib
import os
import signal
import subprocess
from pathlib import Path
import struct
import sys

GOLDEN = 'd7326fa187a5ffd118fd18c422841a8c8aead6320ea5d84f1c88c02e9a57f876'
SHAPES = [(n, 1, 1) for n in range(1, 13)] + [(3, 2, 1), (1, 2, 2), (2, 2, 2)]


# Worker counts permit either one or both of the largest clusters at once.
ORDERS = [(12, 1, 'ascending', 'ascending'), (12, 2, 'descending', 'descending'),
          (13, 3, 'seeded:17', 'seeded:17'), (24, 4, 'ascending', 'interleaved:17'),
          (24, 5, 'descending', 'interleaved:73'), (24, 6, 'seeded:17', 'legacy')]


def verify(data):
    if len(data) != 344064 * 4:
        raise ValueError(f"received {len(data)} bytes")
    offset = 0
    for x, y, z in SHAPES:
        size = x * y * z
        for b in range(2 * size):
            # Two interleaved clusters per grid, with x changing fastest.
            cluster = (b // x) % 2
            blocks = [i for i in range(2 * size) if (i // x) % 2 == cluster]
            rank = blocks.index(b)
            dest = blocks[(rank+1) % size]
            src = blocks[rank-1]
            bx, by, bz = b % x, b // (2*x) % y, b // (2*x*y)
            for t in range(64):
                r = 64 * rank + t
                expected = (
                    bx, by, bz, bx * 64 + t, by, bz, x, y, z, x * 64, y, z,
                    rank, r, size, size * 64, size * 64, r, size * 64, 6, r, size * 64,
                    rank, (rank+1) % size, 0xa0000000 + dest * 256 + (t ^ 32),
                    0xb0000000 + src * 256 + (t ^ 63), 0xc0000000 + dest * 256 + (t ^ 1), rank,
                )
                actual = struct.unpack_from('<28I', data, offset)
                if expected != actual:
                    diffs = [(i, u, v) for i, (u, v) in enumerate(zip(expected, actual)) if u != v]
                    raise ValueError(f'{x}x{y}x{z} block {b} thread {t} (field, expected, actual): {diffs}')
                offset += 28 * 4
    if offset != len(data) or hashlib.sha256(data).hexdigest() != GOLDEN:
        raise ValueError('cluster output length or digest mismatch')


def run(program, order):
    workers, seed, blocks, warps = order
    env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=blocks, CUDA_EMU_WARP_ORDER=warps)
    return subprocess.check_output([program, str(workers), str(seed)], env=env, timeout=40)


def compare(data, golden):
    verify(data)
    if data != golden:
        raise ValueError("GB10 byte mismatch")


def main(capture, binary, faulty):
    golden = Path(capture).read_bytes()
    verify(golden)
    for order in ORDERS:
        data = run(binary, order)
        compare(data, golden)
        print(f'{order}: {len(data)//4:,} words across {len(SHAPES)} shapes matched GB10')

    # The first block in the first two-block cluster receives the damaged
    # value from lane 63 in its neighbour. No other word may change.
    wrong = run(faulty, ORDERS[3])
    expected = bytearray(golden)
    expected[(2 * 64 * 28 + 25) * 4] ^= 1
    if wrong != expected:
        raise ValueError('injected peer write did not change exactly the intended bit')
    try:
        compare(wrong, golden)
    except ValueError as exc:
        if '2x1x1 block 0 thread 0' not in str(exc) or '[(25,' not in str(exc):
            raise
    else:
        raise ValueError('missed corrupted remote write')
    print('one-bit peer write rejected at 2x1x1 block 0 thread 0 field 25')

    guards = {
        'tile': b'tiled_partition cannot partition a cluster group',
        'erased': b'tiled_partition cannot partition a cluster group',
        'rank': b'__cluster_map_shared_rank to a block that the cluster does not have',
        'local': b'__cluster_query_shared_rank of an address outside shared memory',
        'arrive': b'__cluster_barrier_arrive again before __cluster_barrier_wait',
        'wait': b'__cluster_barrier_wait without __cluster_barrier_arrive',
    }
    for case, message in guards.items():
        p = subprocess.run([binary, '2', '1', case], capture_output=True, timeout=10)
        if p.returncode != -signal.SIGABRT or message not in p.stderr:
            raise ValueError(f'{case} failed with {p.returncode}, {p.stderr!r}')
    print(f'{len(guards)} invalid uses rejected with expected diagnostics')


if __name__ == '__main__':
    main(*sys.argv[1:])
