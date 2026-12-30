# SPDX-License-Identifier: Apache-2.0
"""Bracket exact integer values by a binary64 table of floating encodings."""
from bisect import bisect_left
import math

from check import MUTATED, REPLACEMENTS


def values(fraction_bits, exponent_bits):
    exponent_top = (1 << exponent_bits) - 1
    bias = exponent_top // 2
    return tuple(
        math.ldexp(fraction + ((1 << fraction_bits) if exponent else 0),
                   max(exponent, 1) - bias - fraction_bits)
        for exponent in range(exponent_top)
        for fraction in range(1 << fraction_bits)
    )


TABLES = {'f16': values(10, 5), 'bf16': values(7, 8)}


def nearest(value, format_name, mode):
    table = TABLES[format_name]
    magnitude = abs(value)
    hi = bisect_left(table, magnitude)
    if hi < len(table) and table[hi] == magnitude:
        return hi | (0x8000 if value < 0 else 0)
    lo = hi - 1
    if mode == 'rn':
        upper = table[hi] if hi < len(table) else 65536
        below, above = magnitude - table[lo], upper - magnitude
        choose_high = below > above or (below == above and lo % 2 == 1)
    else:
        choose_high = (mode == 'rm' and value < 0) or (mode == 'rp' and value > 0)
    return (hi if choose_high else lo) | (0x8000 if value < 0 else 0)


def expected(raw, forms, mutant):
    result = []
    for i, form in enumerate(forms):
        if mutant and i in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(i)]]
        _, mode, *modifiers, destination, source = form.split('.')
        value = raw - 65536 if source == 's16' and raw & 0x8000 else raw
        if modifiers:
            value = max(0, min(1, value))
        result.append(nearest(value, destination, mode))
    return tuple(result)
