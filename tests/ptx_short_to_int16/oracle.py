# SPDX-License-Identifier: Apache-2.0
"""Decode exact dyadic values in binary64 before rounding to an integer."""
import math

from check import MUTATED, REPLACEMENTS


def decode(raw, source):
    fraction_bits, exponent_bits = (10, 5) if source == 'f16' else (7, 8)
    exponent_top = (1 << exponent_bits) - 1
    bias = exponent_top // 2
    fraction = raw & ((1 << fraction_bits) - 1)
    exponent = (raw >> fraction_bits) & exponent_top
    if exponent == exponent_top:
        value = math.nan if fraction else math.inf
    else:
        significand = fraction + ((1 << fraction_bits) if exponent else 0)
        value = math.ldexp(significand, max(exponent, 1) - bias - fraction_bits)
    return -value if raw & 0x8000 else value


def expected(raw, forms, mutant):
    rounding = {'rni': round, 'rzi': math.trunc, 'rmi': math.floor, 'rpi': math.ceil}
    values = {source: decode(raw, source) for source in ('f16', 'bf16')}
    result = []
    for i, form in enumerate(forms):
        if mutant and i in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(i)]]
        _, mode, destination, source = form.split('.')
        value = values[source]
        minimum, maximum = (-32768, 32767) if destination == 's16' else (0, 65535)
        if math.isnan(value):
            integral = 0
        elif value <= minimum:
            integral = minimum
        elif value >= maximum:
            integral = maximum
        else:
            integral = rounding[mode](value)
        result.append(integral & 0xffff)
    return tuple(result)
