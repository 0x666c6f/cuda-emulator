# SPDX-License-Identifier: Apache-2.0
"""Independent sorted lattice comparison in exact binary64."""
import bisect
import math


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


def convert(word, form):
    _, mode, destination, source = form.split('.')
    src, src_inf = LAYOUT[source]
    dst, inf = LAYOUT[destination]
    magnitude, sign = word & 32767, word & 32768
    if magnitude > src_inf:
        return 0x7fff
    if magnitude == src_inf:
        return sign | inf
    value = src[magnitude]
    away = mode == 'rm' if sign else mode == 'rp'
    high = bisect.bisect_left(dst, value)
    if value >= dst[-1]:
        return sign | (inf if mode == 'rn' or away else inf - 1)
    if value == dst[high]:
        return sign | high
    if mode == 'rn':
        midpoint = (dst[high - 1] + dst[high]) / 2
        away = value > midpoint or (value == midpoint and high % 2 == 0)
    return sign | (high if away else high - 1)


def expected(index, forms, mutant):
    ops = list(forms)
    if mutant:
        ops[0], ops[7] = ops[1], ops[5]
    return tuple(convert(index, op) for op in ops)
