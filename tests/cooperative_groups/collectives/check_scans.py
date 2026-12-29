# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent integer prefix checks for single-warp groups."""
import hashlib
from pathlib import Path
import os
import struct
import subprocess
import sys

GOLDEN = '153e0c4478e3978a5b99e2ddbb058712fe145f75a081e5b764e3e26bec70ca02'
MASK = 0xffffffff


def check_groups(data):
    rows = list(struct.iter_unpack('<48I', data))
    if len(rows) != 112 * 32:
        raise ValueError('wrong number of lanes')
    for block in range(112):
        warp = rows[32*block:32*(block+1)]
        if block < 48:
            size = 1 << (block // 8)
            groups = [warp[i:i+size] for i in range(0, 32, size)]
        else:
            j = block - 48
            mask = MASK >> j if j < 32 else (j+1)*0x9e3779b9 & MASK
            groups = [[row for i, row in enumerate(warp) if mask & (1 << i)]]
        for group in groups:
            values = [row[0] for row in group]
            for rank, row in enumerate(group):
                if row[2:4] != (rank, len(group)):
                    raise ValueError(f'wrong group at {block}, {rank}')
                inc = sum(values[:rank+1]) & MASK
                exc = sum(values[:rank]) & MASK
                if row[4:7] != (sum(values) & MASK, inc, exc) or row[37:39] != (inc, exc):
                    raise ValueError(f'wrong sum at {block}, {rank}')
                for slot, op in [(7, max), (10, min)]:
                    expected = op(values), op(values[:rank+1]), op(values[:rank], default=0)
                    if row[slot:slot+3] != expected:
                        raise ValueError(f'wrong extremum at {block}, {rank}')


def main(binary, capture=None):
    raw = None
    if capture:
        raw = Path(capture).read_bytes()
        if hashlib.sha256(raw).hexdigest() != GOLDEN:
            raise SystemExit('unexpected scan capture')
    for order in ('ascending', 'descending', 'seeded:17'):
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order)
        data = subprocess.check_output([binary], env=env, timeout=30)
        if hashlib.sha256(data).hexdigest() != GOLDEN:
            raise SystemExit(f'GB10 mismatch for {order}')
        if raw is not None and data != raw:
            raise SystemExit(f'raw capture mismatch for {order}')
        check_groups(data)
        bad = bytearray(data)
        bad[4 * 5] ^= 1
        try:
            check_groups(bad)
        except ValueError as exc:
            if 'wrong sum' not in str(exc):
                raise
        else:
            raise SystemExit('corrupted inclusive scan passed')
        print(f'{order}: {len(data)} bytes matched GB10, integer oracle and damaged scan control passed')


if __name__ == '__main__':
    main(*sys.argv[1:])
