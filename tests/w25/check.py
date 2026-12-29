# SPDX-License-Identifier: Apache-2.0
"""Row-major integer reference for the finite W25 cases in check.cpp."""
from random import Random
from struct import pack, unpack
from subprocess import run, PIPE
import sys


def half(x):
    # Units of 2^-24, including subnormals.
    e, m = (x >> 10) & 31, x & 1023
    mag = (1024 + m) << (e - 1) if e else m
    return -mag if x & 32768 else mag


def cut(x, bits):
    mag = abs(x) >> bits << bits
    return -mag if x < 0 else mag


def nearest(x):
    bits = abs(x).bit_length() - 24
    if bits <= 0:
        return x
    q, rem = divmod(x, 1 << bits)
    mid = 1 << (bits - 1)
    return (q + (rem > mid or (rem == mid and q % 2))) << bits


def word(x):
    # All nonzero sums in units of 2^-72 are normal FP32 values.
    if not x:
        return 0
    e = abs(x).bit_length() - 1
    m = (abs(x) << 23) >> e
    return ((x < 0) << 31) | ((e - 72 + 127) << 23) | (m & 0x7fffff)


def dot(a, b):
    # Products and accumulator in units of 2^-48. The alignment exponent
    # uses the two fields before normalization, even for a subnormal factor.
    c = 0
    for start in range(0, 64, 16):
        terms = [(c, abs(c).bit_length() - 1)]
        for i in range(start, start + 16):
            if a[i] and b[i]:
                top = max(10, abs(a[i]).bit_length() - 1) + max(10, abs(b[i]).bit_length() - 1)
                terms.append((a[i] * b[i], top))
        shift = max(0, max(e for _, e in terms) - 25)
        total = sum(cut(x, shift) for x, _ in terms)
        c = cut(total, max(0, abs(total).bit_length() - 24))
    return c


def case(rng, parts, powers):
    # Reconstruct the four FP16 levels from their exact rational values.
    levels = [v << 12 for v in (-6188, -1855, 1855, 6188)]
    raw = bytearray()
    outputs = [[], []]
    for g in range(4 * parts):
        if g % 4 == 0:
            sums = [[0] * 128 for _ in outputs]
        codes = [[rng.randrange(4) for _ in range(64)] for _ in range(16)]
        for row in codes:
            for i in range(0, 64, 16):
                # Byte 0 stores even elements of the first eight, byte 1 odd.
                for j in (0, 1, 8, 9):
                    raw.append(sum(row[i + j + 2*k] << (2*k) for k in range(4)))
        scale = [(rng.randrange(8, 18) << 10) | (0 if powers else rng.randrange(1024)) for _ in codes]
        raw.extend(pack('<16H', *scale))
        x = [[rng.randrange(0x4400) | (rng.randrange(2) << 15) for _ in range(64)] for _ in range(8)]
        if g % 4 == 0:
            x[-1] = [0] * 64
        for row in x:
            raw.extend(pack('<64H', *row))
        for r, row in enumerate(codes):
            for t, route in enumerate(x):
                i = 8 * r + t
                p = half(scale[r]) * dot([levels[v] for v in row], list(map(half, route)))
                sums[0][i] = nearest(sums[0][i] + p)
                sums[1][i] = nearest(sums[1][i] + nearest(p))
        for out, values in zip(outputs, sums):
            out.append(values.copy())
    if parts == 4:
        for out in outputs:
            reduced = [0] * 128
            for part in out[3::4]:
                reduced = [nearest(a + b) for a, b in zip(reduced, part)]
            out.append(reduced)
    return raw, [[word(x) for row in out for x in row] for out in outputs]


def main(exe):
    refused = run([exe, 'outside'], stderr=PIPE)
    if not refused.returncode or b'outside a running lane' not in refused.stderr:
        raise ValueError('missing running-lane check')
    for powers in (False, True):
        raw, expected = bytearray(), []
        for parts in (1, 4):
            data, (once, twice) = case(Random(48289 + parts), parts, powers)
            diff = sum(a != b for a, b in zip(once, twice))
            print(parts, 'parts, powers', powers, 'words per mode', len(once), 'different', diff)
            if (diff == 0) != powers:
                raise ValueError('ineffective rounding control')
            raw.extend(data)
            expected.extend(once + twice)
        got = run([exe], input=raw, stdout=PIPE, check=True).stdout
        for i, (x, y) in enumerate(zip(unpack(f'<{len(expected)}I', got), expected)):
            if x != y:
                raise ValueError(f'word {i}: got {x:08x}, expected {y:08x}')


if __name__ == '__main__':
    main(sys.argv[1])
