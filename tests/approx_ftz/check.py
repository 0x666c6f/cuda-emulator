# SPDX-License-Identifier: Apache-2.0
"""High precision comparisons with exact binary32 inputs and a single final rounding."""
from decimal import Decimal as D, getcontext, ROUND_HALF_EVEN
import random
import struct
import subprocess
import sys

SIGN, LOW, INF, NAN, ONE = 1 << 31, 1 << 23, 0x7f800000, 0x7fffffff, 0x3f800000
getcontext().prec = 90
TWO = D(2)


def positive_word(x):
    """Round a nonnegative Decimal directly to the binary32 grid and flush the result."""
    if not x:
        return 0
    n, d = x.as_integer_ratio()
    e = n.bit_length() - d.bit_length()
    if (n << max(0, -e)) < (d << max(0, e)):
        e -= 1
    e = max(-126, e)
    sig = int((x * (TWO ** (23 - e))).to_integral_value(rounding=ROUND_HALF_EVEN))
    raw = ((e + 126) << 23) + sig
    return min(raw, INF) if raw >= LOW else 0


def expected(w):
    a, sign = w & (SIGN - 1), w & SIGN
    if a > INF:
        return NAN, NAN, NAN, 0, 0
    if a == INF:
        return 0 if sign else INF, sign, NAN if sign else 0, 0, 0
    if a < LOW:
        return ONE, sign | INF, sign | INF, 0, 0
    x = D.from_float(struct.unpack('=f', struct.pack('=I', a))[0])
    # Limit only where the result cannot be near a rounding boundary.
    ex = (0 if sign else INF) if x >= 150 else positive_word(TWO ** (-x if sign else x))
    inv = sign | positive_word(1 / x)
    root = x.sqrt()
    rsqrt = NAN if sign else positive_word(1 / root)
    in_range = TWO**-60 <= x <= TWO**100
    return ex, inv, rsqrt, inv if in_range else 0, positive_word(root) if in_range and not sign else 0


def inputs():
    mag = {0x3b429d37, 0, 1, 0x400000, LOW-1, INF-1, INF, INF+1, 0x7fc00000, NAN}
    for e in range(1, 255):
        for f in (0, 1, 2, 0x123456, 0x3fffff, 0x400000, 0x7ffffe, 0x7fffff):
            mag.add((e << 23) | f)
    for k in range(1, 1041):
        center = struct.unpack('=I', struct.pack('=f', k/8))[0]
        mag.update((center-1, center, center+1))
    rng = random.Random(6197)
    for _ in range(4096):
        mag.add(rng.randrange(0x32800000, 0x43000000))
        mag.add(rng.randrange(SIGN))
    return sorted(m | s for m in mag for s in (0, SIGN))


def main():
    words = inputs()
    data = struct.pack(f'={len(words)}I', *words)
    raw = subprocess.check_output([sys.argv[1]], input=data, timeout=30)
    if len(raw) != 24 * len(words):
        raise SystemExit('wrong output size')
    corrected = [0, 0]
    for w, (echo, *got) in zip(words, struct.iter_unpack('=6I', raw)):
        want = expected(w)
        if echo != w or tuple(got) != want:
            raise SystemExit(f'{w:08x}: echo {echo:08x}, got {list(map(hex,got))}, expected {list(map(hex,want))}')
        for i in range(2):
            corrected[i] += bool(got[3+i])
    print(f'{len(words)} encodings, {3*len(words)} seed words under four rounding modes')
    print(f'{corrected[0]} corrected reciprocals, {corrected[1]} corrected square roots')


if __name__ == '__main__':
    main()
