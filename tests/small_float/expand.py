# SPDX-License-Identifier: Apache-2.0
"""All ordered byte pairs in the four FP8 encodings."""
from pathlib import Path
import hashlib
import math
import struct
import sys

def value(kind, byte):
    if kind == 'e8m0':
        return math.nan if byte == 255 else math.ldexp(1., byte - 127)
    if kind == 'ue5m3':
        if byte == 255:
            return math.nan
        mag, sign = byte, 1
    else:
        mag, sign = byte & 127, -1 if byte & 128 else 1
        if kind == 'e4m3' and mag == 127:
            return math.nan
        if kind == 'e5m2' and mag >= 124:
            return sign * math.inf if mag == 124 else math.nan
    radix = 4 if kind == 'e5m2' else 8
    bias = 7 if kind == 'e4m3' else 15
    exp, mantissa = divmod(mag, radix)
    frac = mantissa / radix + int(exp != 0)
    return math.ldexp(sign * frac, max(1, exp) - bias)


def word(kind, byte, half):
    x = value(kind, byte)
    if math.isnan(x):
        return 0x7fff
    if half:
        if abs(x) > 65504:
            x = math.copysign(math.inf, x)
        return int.from_bytes(struct.pack('<e', x), 'little')
    return int.from_bytes(struct.pack('<f', x), 'little') >> 16


def check(path):
    data = Path(path).read_bytes()
    if len(data) != 65536 * 14 * 4:
        raise ValueError('bad length')
    errors = 0
    index = 0
    for kind in ('e4m3', 'e5m2', 'e8m0', 'ue5m3'):
        for half in ([False] if kind == 'e8m0' else [True, False]):
            table = [word(kind, i, half) for i in range(256)]
            for paired in (False, True):
                buf = bytearray()
                for i in range(65536):
                    expected = table[i & 255] | (table[i >> 8] << 16 if paired else 0)
                    off = 4 * (14 * i + index)
                    actual = data[off:off+4]
                    buf.extend(actual)
                    if actual != expected.to_bytes(4, 'little'):
                        if errors < 4:
                            print('difference', index, hex(i), actual.hex(), hex(expected))
                        errors += 1
                print(kind, 'half' if half else 'bf16', 'pair' if paired else 'scalar',
                      hashlib.sha256(buf).hexdigest())
                index += 1
    print('wrong', errors, 'of', len(data) // 4)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    check(sys.argv[1])
