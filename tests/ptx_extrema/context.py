# SPDX-License-Identifier: Apache-2.0
"""Compare the two GPU contexts on identical NaN input pairs, bit for bit."""
from collections import Counter
import struct
import sys
from pathlib import Path


def take(file, layout):
    data = file.read(struct.calcsize(layout))
    if len(data) != struct.calcsize(layout):
        raise SystemExit('short GPU capture')
    return struct.unpack(layout, data)


def compare(work):
    quiet = 1 << 51
    counts = Counter()
    with (work / 'collision.in').open('rb') as x, (work / 'collision.out').open('rb') as y, \
         (work / 'holdout.in').open('rb') as u, (work / 'holdout.out').open('rb') as v:
        for i in range(1 << 20):
            a, b, c, _ = take(u, '<QQII')
            lo, hi, rlo, rhi, xlo, xhi, gt, lt, pf, qf = take(v, '<6Q4I')
            qa, qb = a | quiet, b | quiet
            if qa == qb or any(x not in (qa, qb) for x in (lo, hi, rlo, rhi, xlo, xhi)):
                raise SystemExit(f'input collision or unexpected double result at row {i}')
            # d is always a NaN. +0 wins max(-0, +0), -0 wins min(-0, +0).
            nan = c & 0x7fffffff > 0x7f800000
            above = 0 if nan or c >> 31 else c
            below = 0 if nan or not c >> 31 else c
            pair = 0x7fffffff if nan else c
            if (gt, lt, pf, qf) != (above, below, pair, pair):
                raise SystemExit(f'unexpected single result at row {i}')
            if i < 1 << 19:
                if take(x, '<32xQQ') != (a, b):
                    raise SystemExit(f'different inputs at row {i}')
                vlo, vhi = take(y, '<320xQQ')
                for name, left, right in [('min', vlo, lo), ('max', vhi, hi)]:
                    if left not in (qa, qb):
                        raise SystemExit(f'unexpected {name} at row {i}')
                    counts[name, 'A' if left == qa else 'B', 'A' if right == qa else 'B'] += 1
        if x.read(1) or y.read(1) or u.read(1) or v.read(1):
            raise SystemExit('oversize GPU capture')
    print('operator, standalone result, repeated result, count')
    for key in sorted(counts):
        print(*key, counts[key])
    print('different answers on identical inputs', sum(n for (_, l, r), n in counts.items() if l != r))


if __name__ == '__main__':
    compare(Path(sys.argv[1]))
