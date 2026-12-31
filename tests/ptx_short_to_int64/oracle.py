# SPDX-License-Identifier: Apache-2.0
"""Decode the 16-bit format, then round in Python's unbounded integer domain."""
import math
import struct
from check import MUTATED, REPLACEMENTS


def expected(raw, forms, mutant):
    rounding = {'rni': round, 'rzi': math.trunc, 'rmi': math.floor, 'rpi': math.ceil}
    values = {'f16': struct.unpack('<e', struct.pack('<H', raw))[0],
              'bf16': struct.unpack('<f', struct.pack('<I', raw << 16))[0]}
    result = []
    for i, form in enumerate(forms):
        if mutant and i in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(i)]]
        _, mode, destination, source = form.split('.')
        value = values[source]
        low, high = (-(1 << 63), (1 << 63) - 1) if destination == 's64' else (0, (1 << 64) - 1)
        if math.isnan(value):
            integral = 0 if mutant and i == 8 else 1 << 63
        elif value <= low:
            integral = low
        elif value >= high:
            integral = high
        else:
            integral = rounding[mode](value)
        result.append(integral & ((1 << 64) - 1))
    return tuple(result)
