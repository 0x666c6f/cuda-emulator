# SPDX-License-Identifier: Apache-2.0
"""Decode with binary64 and use Python integer rounding before re-encoding."""
import math
import struct
from check import MUTATED, REPLACEMENTS


def decode(raw, kind):
    if kind == 'f16':
        return struct.unpack('<e', struct.pack('<H', raw))[0]
    return struct.unpack('<f', struct.pack('<I', raw << 16))[0]


def encode(value, kind):
    if kind == 'f16':
        return struct.unpack('<H', struct.pack('<e', value))[0]
    return struct.unpack('<I', struct.pack('<f', value))[0] >> 16


def expected(raw, forms, mutant):
    rounding = {'rni': round, 'rzi': math.trunc, 'rmi': math.floor, 'rpi': math.ceil}
    result = []
    for i, form in enumerate(forms):
        if mutant and i in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(i)]]
        _, mode, *modifiers, kind, _ = form.split('.')
        value = decode(raw, kind)
        if math.isnan(value):
            result.append(0 if modifiers else 0x7fff)
            continue
        if not math.isinf(value):
            rounded = rounding[mode](value)
            value = float(rounded) if rounded else math.copysign(0.0, value)
        if modifiers:
            value = max(0.0, min(1.0, value))
        result.append(encode(value, kind))
    return tuple(result)
