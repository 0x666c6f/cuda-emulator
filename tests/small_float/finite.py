"""Generate raw inputs or check the 108 outputs of each row. Little endian."""
import hashlib
import random
import struct
import sys
from bisect import bisect_left
from pathlib import Path

COUNT = 65536
# Positive values in units of 1/16, enumerated independently of the converter.
GRIDS = (
    (0, 8, 16, 24, 32, 48, 64, 96),
    (*range(0, 32, 2), *range(32, 64, 4), *range(64, 128, 8)),
    (*range(8), *range(8, 16, 2), *range(16, 32, 4), *range(32, 64, 8),
     *range(64, 128, 16), *range(128, 256, 32), *range(256, 512, 64)),
)
SOURCES = (('d', 64, 52), ('f', 32, 23), ('e', 16, 10), ('b', 16, 7))
ROW = struct.Struct('<QQIIHHHHI12x')


def bits(fmt, value):
    if fmt == 'b':
        return bits('f', value) >> 16
    return int.from_bytes(struct.pack('<' + fmt, value), 'little')


def wide(rng, fmt, width, mantissa):
    inf = bits(fmt, float('inf'))
    values = {0, 1, (1 << mantissa) - 1, 1 << mantissa, inf - 1, inf, inf + 1,
              inf | (1 << (mantissa - 1)), (1 << (width - 1)) - 1}
    for grid in GRIDS:
        for x in [v / 16 for v in grid[1:]] + [(a + b) / 32 for a, b in zip(grid, grid[1:])]:
            u = bits(fmt, x)
            values.update((u - 1, u, u + 1))
    out = [u | (s << (width - 1)) for u in sorted(values) for s in (0, 1)]
    out.extend(rng.getrandbits(width) for _ in range(COUNT - len(out)))
    return out


def cases():
    rng = random.Random(460135)
    d, f = (wide(rng, *src) for src in SOURCES[:2])
    for i in range(COUNT):
        j = (i * 40503 + 29989) & 65535
        yield d[i], d[j], f[i], f[j], i, j, i, j, i


def expected(grid, spacing, src):
    fmt, width, _ = src
    # Positive IEEE words sort by value. All breakpoints, including the
    # midpoints, are exact even in the shortest of these input types.
    marks = [bits(fmt, v / 16) for v in grid]
    ties = [bits(fmt, (a + b) / 32) for a, b in zip(grid, grid[1:])]
    inf = bits(fmt, float('inf'))
    sign = 1 << (width - 1)
    cap = len(grid) - 1

    def codes(word):
        u, s = word & (sign - 1), len(grid) if word & sign else 0
        if u > inf:
            return (cap,) * 4
        idx = bisect_left(marks, u)
        if idx > cap or marks[idx] == u:
            return (s | min(idx, cap),) * 4
        lo, hi = s | (idx - 1), s | idx
        mid = ties[idx - 1]
        rn = hi if u > mid or (u == mid and lo & 1) else lo
        return rn, lo, lo if s else hi, hi if s else lo

    def pair(x, y):
        return [(a, a | (b << spacing)) for a, b in zip(codes(x), codes(y))]
    return pair


def expand(grid, fmt):
    return [bits(fmt, s * (v / 16)) for s in (1, -1) for v in grid]


def compare(path):
    data = Path(path).read_bytes()
    record = struct.Struct('<108I')
    if len(data) != COUNT * record.size:
        raise ValueError('incorrect length')
    errors = 0
    for k, grid in enumerate(GRIDS):
        shift = 8 if k else 4
        mask = 2 * len(grid) - 1
        tables = [expected(grid, shift, src) for src in SOURCES]
        emit = [expand(grid, fmt) for fmt in ('e', 'b')]
        digests = [hashlib.sha256() for _ in range(12)]
        swapped = [0] * 6
        directed = [0] * 4
        for row, x in enumerate(cases()):
            words = record.unpack_from(data, row * record.size)[36*k:36*k+36]
            pairs = [table(*x[2*i:2*i+2]) for i, table in enumerate(tables)]
            want = [v for mode in zip(*pairs) for pair in mode for v in pair]
            for i, p in enumerate(pairs):
                directed[i] += p[0][1] != p[1][1]
            for table in emit:
                a, b = table[x[8] & mask], table[(x[8] >> shift) & mask]
                want.extend((a, a | (b << 16)))
            for i, word in enumerate(words):
                n = i % 8 if i < 32 else i - 24
                digests[n].update(word.to_bytes(4, 'little'))
                if n & 1:
                    width = shift if i < 32 else 16
                    swapped[n // 2] += word >> width != word & ((1 << width) - 1)
                if word != want[i]:
                    if errors < 4:
                        print('difference', k, row, i, hex(word), hex(want[i]), [hex(v) for v in x])
                    errors += 1
        print('format', k, 'swapped', swapped, 'nearest vs zero', directed)
        if not all(swapped + directed):
            raise ValueError('insensitive control')
        for n, digest in enumerate(digests):
            print(k, n, COUNT * (4 if n < 8 else 1), digest.hexdigest())
    print('wrong', errors, 'of', COUNT * 108, 'sha256', hashlib.sha256(data).hexdigest())
    return int(errors != 0)


if __name__ == '__main__':
    if sys.argv[1:] == ['--generate']:
        for row in cases():
            sys.stdout.buffer.write(ROW.pack(*row))
    else:
        sys.exit(compare(sys.argv[1]))
