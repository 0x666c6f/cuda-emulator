# SPDX-License-Identifier: Apache-2.0
"""Independent sorted lattice comparison in exact binary64."""
import bisect
import math
import struct


def lattice(fraction, bias):
    unit = 1 << fraction
    infinity = (2 * bias + 1) * unit
    values = []
    for code in range(infinity):
        exponent, payload = divmod(code, unit)
        values.append(math.ldexp(payload + (unit if exponent else 0),
                                 max(1, exponent) - bias - fraction))
    values.append(math.ldexp(1, bias + 1))
    return values, infinity


LAYOUT = {'f16': lattice(10, 15), 'bf16': lattice(7, 127)}


def input_bits(index):
    phase, n = index // 2 % 8, index // 16
    sign = (index % 2) << 31
    word = (
        n * 104729 % (1 << 23), 0x00800000 + n - 2048,
        0x33800000 + n - 2048, 0x387fe000 + n - 2048,
        0x477ff000 + n - 2048, 0x7f800000 | (n * 262147 % (1 << 23)),
        n * 0x85ebca6b % (1 << 31), (n << 16) | (0x7fff + n % 3),
    )[phase]
    return sign | word


def convert(word, form):
    _, mode, *policy, destination, _ = form.split('.')
    dst, inf = LAYOUT[destination]
    sign = (word >> 31) << 15
    value, = struct.unpack('<f', struct.pack('<I', word & 0x7fffffff))
    if math.isnan(value):
        return 0x7fff
    if sign and 'relu' in policy:
        return 0
    finite = 'satfinite' in policy
    if math.isinf(value):
        return sign | (inf - finite)
    if value >= dst[-1]:
        return sign | (inf if mode == 'rn' and not finite else inf - 1)
    high = bisect.bisect_left(dst, value)
    if value == dst[high]:
        return sign | high
    midpoint = (dst[high - 1] + dst[high]) / 2
    up = mode == 'rn' and (value > midpoint or (value == midpoint and high % 2 == 0))
    return sign | min(high if up else high - 1, inf - finite)


def expected(index, forms, mutant):
    word = input_bits(index)
    return tuple(convert(word, forms[{2: 1, 10: 9}.get(column, column)] if mutant else form)
                 for column, form in enumerate(forms))
