# SPDX-License-Identifier: Apache-2.0
"""Decode IEEE binary16 directly, then round and clamp to each byte range."""
import math
import struct
from check import MUTATED, REPLACEMENTS


def expected(raw, forms, mutant):
    rounding = {'rni': round, 'rzi': math.trunc, 'rmi': math.floor, 'rpi': math.ceil}
    value = struct.unpack('<e', struct.pack('<H', raw))[0]
    result = []
    for i, form in enumerate(forms):
        if mutant and i in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(i)]]
        _, mode, destination, _ = form.split('.')
        low, high = (-128, 127) if destination == 's8' else (0, 255)
        if math.isnan(value):
            integral = 0
        elif value <= low:
            integral = low
        elif value >= high:
            integral = high
        else:
            integral = rounding[mode](value)
        result.append(integral & 0xffff)
    return tuple(result)
