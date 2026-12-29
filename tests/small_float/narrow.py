# SPDX-License-Identifier: Apache-2.0
"""FP8 narrowing by ordered exact values, independent of significand shifts."""
from bisect import bisect_left
import hashlib
import math
from pathlib import Path
import random
import struct
import sys

COUNT = 65536
ROW = struct.Struct('<QQIIHHHH16x')
RESULT = struct.Struct('<144I')
SOURCES = ('d', 'f', 'e', 'b')
KINDS = ('e4m3', 'e5m2', 'e8m0', 'ue5m3')


def grid(radix, bias, last):
    # Include one virtual successor for the overflow interval.
    out = [math.ldexp(i / radix, 1 - bias) for i in range(radix)]
    for i in range(radix, last + 2):
        e, m = divmod(i, radix)
        out.append(math.ldexp(1 + m / radix, e - bias))
    return out


GRIDS = (grid(8, 7, 126), grid(4, 15, 123),
         [math.ldexp(1., e) for e in range(-127, 129)], grid(8, 15, 254))


def wide(rng, fmt, mantissa, width):
    def bits(v):
        return int.from_bytes(struct.pack('<' + fmt, v), 'little')
    inf = bits(math.inf)
    values = {0, 1, (1 << mantissa) - 1, 1 << mantissa, inf - 1, inf, inf + 1,
              inf + (1 << (mantissa - 2)), inf + (1 << (mantissa - 1)),
              (1 << (width - 1)) - 1}
    for marks in GRIDS:
        for v in marks + [(a + b) / 2 for a, b in zip(marks, marks[1:])]:
            if v == 0 or (fmt == 'f' and v >= 2.**128):
                continue
            u = bits(v)
            values.update((u - 1, u, u + 1))
    out = [v | (s << (width - 1)) for v in sorted(values) for s in (0, 1)]
    if len(out) > COUNT:
        raise ValueError('lost boundary coverage')
    out.extend(rng.getrandbits(width) for _ in range(COUNT - len(out)))
    return out


def cases():
    rng = random.Random(80135)
    d, f = wide(rng, 'd', 52, 64), wide(rng, 'f', 23, 32)
    for i in range(COUNT):
        j = (i * 40503 + 29989) & 65535
        yield d[i], d[j], f[i], f[j], i, j, i, j


def decode(fmt, word):
    if fmt == 'b':
        word <<= 16
        fmt = 'f'
    size = struct.calcsize('<' + fmt)
    value = struct.unpack('<' + fmt, word.to_bytes(size, 'little'))[0]
    return abs(value), (word >> (8 * size - 1)) << 7, word


def answers(k, src, decoded):
    """Return one or four results, each as (unsaturated, saturated)."""
    x, sign, word = decoded
    modes = 1 if k < 2 else 4
    if math.isnan(x):
        code = 255 if k >= 2 else 127
        if k < 2 and src == 'd':
            code = sign | (127 if k == 0 else 126 + (word // 2**50) % 2)
        return [(code, code)] * modes
    if k >= 2:
        sign = 0
    marks = GRIDS[k]
    cap = len(marks) - 2
    if math.isinf(x):
        return [(sign | (cap + 1), sign | cap)] * modes
    # Compare against exact dyadic midpoints. Never subtract nearly equal
    # distances, which could erase a one-ULP difference in binary64.
    hi = bisect_left(marks, x)
    if hi > cap:
        hi = cap + 1
    lo = hi if not hi or marks[hi] == x else hi - 1
    if hi == cap + 1:
        lo = cap
    mid = (marks[lo] + marks[hi]) / 2
    nearest = hi if x > mid or (x == mid and (k == 2 or lo % 2)) else lo
    return [(sign | q, sign | min(q, cap)) for q in (nearest, lo, hi, lo)[:modes]]


def expected(row):
    inputs = [(fmt, decode(fmt, a), decode(fmt, b))
              for fmt, a, b in zip(SOURCES, row[::2], row[1::2])]
    per_kind = []
    for k in range(4):
        pairs = [(answers(k, src, a), answers(k, src, b))
                 for src, a, b in inputs if k != 2 or src != 'e']
        per_kind.append(pairs)
    for sat in (0, 1):
        for mode in range(4):
            for k in range(0 if mode == 0 else 2, 4):
                for left, right in per_kind[k]:
                    a, b = left[mode][sat], right[mode][sat]
                    yield a
                    yield a | (b << 8)


def compare(path):
    data = Path(path).read_bytes()
    if len(data) != COUNT * RESULT.size:
        raise ValueError('incorrect length')
    errors = 0
    swapped = [0] * 72
    saturation = [0] * 72
    directed = [0] * 14
    for i, row in enumerate(cases()):
        got = RESULT.unpack_from(data, i * RESULT.size)
        want = tuple(expected(row))
        if got != want:
            for j, (a, b) in enumerate(zip(got, want)):
                if a != b:
                    if errors < 4:
                        print('difference', i, j, hex(a), hex(b), [hex(v) for v in row])
                    errors += 1
        for j in range(72):
            pair = got[2*j + 1]
            swapped[j] += (pair & 255) != pair >> 8
            saturation[j] += got[j] != got[j + 72]
        for j in range(14):
            directed[j] += got[16+j] != got[30+j]
    # One digest per parameter combination, grouped by the public name.
    for j in range(144):
        buf = b''.join(data[t:t+4] for t in range(4*j, len(data), RESULT.size))
        print(j, COUNT, hashlib.sha256(buf).hexdigest())
    print('wrong', errors, 'of', len(data) // 4)
    print('swapped', sum(swapped), 'saturation', sum(saturation), 'nearest vs zero', sum(directed))
    if errors or not all(swapped + saturation + directed):
        raise SystemExit(1)


if __name__ == '__main__':
    if sys.argv[1:] == ['--generate']:
        for row in cases():
            sys.stdout.buffer.write(ROW.pack(*row))
    else:
        compare(sys.argv[1])
