# SPDX-License-Identifier: Apache-2.0
"""Generate one synthetic packet and compare six packed conversions."""
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import zlib

PAIR = struct.Struct('<II')
HALVES = 2 * 65536
PACKED = 65536


def raw(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def singles():
    # The finite FP8 lattices, their midpoints and all one-word neighbors
    # are exact binary fractions. Add the separate overflow transitions.
    codes = {0, 1, 0x007fffff, 0x00800000, 0x7f7fffff, 0x7f800000,
             0x7f800001, 0x7fa00000, 0x7fc12345, 0x7fffffff}
    for frac, bias, last, overflow in [(3, 7, 126, 464), (2, 15, 123, 61440)]:
        previous = 0
        for code in range(1, last + 1):
            e, f = divmod(code, 1 << frac)
            v = ((1 << frac if e else 0) + f) * 2.0 ** (max(e, 1) - bias - frac)
            for x in (v, (previous + v) / 2):
                codes.update(raw(x) + d for d in (-1, 0, 1))
            previous = v
        codes.update(raw(overflow) + d for d in (-1, 0, 1))
    for sign in (0, 1 << 31):
        for m in sorted(codes):
            a, b = sign | m, raw(1 if sign else -2)
            yield a, b
            yield b, a
    for a, b in [(0x3f880001, 0xbf97ffff), (0x3f900001, 0xbfafffff),
                 (0x37000001, 0xb7bfffff), (0x3a800001, 0xbb3fffff),
                 (0, 0x80000000), (0x7f800000, 0xff800000), (0xff800001, 0x7fc12345)]:
        yield a, b
        yield b, a


def packet():
    pairs = list(singles())
    n = len(pairs)
    for h in range(65536):
        anchor = 0x3c00 if h & 0x8000 else 0xc000
        pairs.append((h << 16 | anchor, 0))
        pairs.append((anchor << 16 | h, 0))
    pairs.extend((p, 0) for p in range(PACKED))
    return n, struct.pack('<I', n) + b''.join(PAIR.pack(*p) for p in pairs)


INPUT = '65374d51dbb1705b5614966311a7a8dc793c9cb8cb78f6788ba1156d5adc3b25'
DEVICE = '817cd6760088e8367df1968c5e08e689b993533b3c0e7f0c3679dafaeac5f4c9'


def verify(data, expected):
    got = hashlib.sha256(data).hexdigest()
    if got != expected:
        raise ValueError(f'packet digest {got}, expected {expected}')


def store(data):
    verify(data, DEVICE)
    # Eight byte planes put the equal high bytes next to each other.
    planes = b''.join(data[i::8] for i in range(8))
    digits = zlib.compress(planes, 9).hex()
    for i in range(0, len(digits), 96):
        print(digits[i:i + 96])


def load(size):
    digits = Path(__file__).with_name('gb10.hex').read_text(encoding='ascii')
    stream = zlib.decompressobj()
    planes = stream.decompress(bytes.fromhex(digits), size + 1)
    if len(planes) != size or not stream.eof or stream.unused_data:
        raise ValueError('bad capture length or trailing bytes')
    data = bytearray(size)
    for i in range(8):
        data[i::8] = planes[i * (size // 8):(i + 1) * (size // 8)]
    verify(data, DEVICE)
    return data


def compare(n, inputs, host, device):
    total = n + HALVES + PACKED
    if len(host) != 8 * total or len(device) != 8 * (total + n):
        raise ValueError('wrong result count')
    good = True
    for op, start, count, bits, expected_nan, expected_swaps in [
            ('f32', 0, n, 8, (20, 20), (4444, 4444)),
            ('f16x2', n, HALVES, 8, (4092, 4092), (131072, 131072)),
            ('expand', n + HALVES, PACKED, 16, (1024, 3072), (65278, 65250))]:
        for fmt, name in enumerate(('e4m3', 'e5m2')):
            mask = (1 << bits) - 1
            finite_or_inf = 0x7c00 if bits == 16 else (126, 124)[fmt]
            raw_bad = nan_bad = other_bad = nan_lanes = swaps = via = 0
            first = first_via = None
            for i in range(count):
                pos = (start + i) * 8
                got = PAIR.unpack_from(host, pos)[fmt]
                ref = PAIR.unpack_from(device, pos)[fmt]
                if (got | ref) >> (2 * bits):
                    raise ValueError('unexpected high bits')
                if got != ref:
                    raw_bad += 1
                    if first is None:
                        a, b = PAIR.unpack_from(inputs, 4 + pos)
                        first = f'{i} in={a:08x},{b:08x} host={got:08x} GB10={ref:08x}'
                for shift in (0, bits):
                    h, d = (got >> shift) & mask, (ref >> shift) & mask
                    hn = (h & (mask >> 1)) > finite_or_inf
                    dn = (d & (mask >> 1)) > finite_or_inf
                    nan_lanes += dn
                    nan_bad += hn != dn
                    other_bad += not hn and not dn and h != d
                # Independently measured reversed source pair.
                j = i ^ 1 if bits == 8 else ((i & 255) << 8) | (i >> 8)
                opposite = PAIR.unpack_from(device, (start + j) * 8)[fmt]
                if opposite != ((ref & mask) << bits | ref >> bits):
                    raise ValueError(f'{name} {op} element order at {i}')
                swaps += ref != opposite
                if op == 'f32':
                    two = PAIR.unpack_from(device, (total + i) * 8)[fmt]
                    if ref != two:
                        via += 1
                        if first_via is None:
                            first_via = (i, ref, two)
            print(f'{name} {op} pairs={count} raw_bad={raw_bad} NaN_elements={nan_lanes} '
                  f'class_bad={nan_bad} nonNaN_bad={other_bad} swap={swaps} first={first}')
            good &= (raw_bad, nan_bad, other_bad, nan_lanes, swaps) == (
                0, 0, 0, expected_nan[fmt], expected_swaps[fmt])
            if op == 'f32':
                print(f'{name} via-half changes={via}/{n} first={first_via}')
                good &= via == (508, 496)[fmt] and first_via == ((246, 12)[fmt], 0x01c0, 0x00c0)
    if not good:
        raise ValueError('packed FP8 capture mismatch')


def main(args):
    n, inputs = packet()
    verify(inputs, INPUT)
    if args == ['inputs']:
        sys.stdout.buffer.write(inputs)
    elif args == ['freeze']:
        store(sys.stdin.buffer.read())
    elif len(args) == 1:
        device = load(8 * (n * 2 + HALVES + PACKED))
        host = subprocess.run(args, input=inputs, stdout=subprocess.PIPE, check=True, timeout=30)
        compare(n, inputs, host.stdout, device)
    else:
        raise SystemExit('check.py inputs | freeze | HOST_BINARY')


if __name__ == '__main__':
    main(sys.argv[1:])
