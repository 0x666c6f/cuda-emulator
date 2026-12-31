# SPDX-License-Identifier: Apache-2.0
"""Round binary64 in its native host representation and clip to the exact integer bounds."""
import math
import struct
from check import MUTATED, REPLACEMENTS


def source_word(i):
    sign = (i % 2) << 63
    if i < 8192:
        return sign | ((i // 2) << 40)
    if i < 40960:
        edges = (0.5, 1.0, 1.5, 2.5, 127.5, 128.0, 255.5, 256.0,
                 32767.5, 32768.0, 65535.5, 65536.0,
                 2**-1022, 2**-1021, 126.5, 254.5)
        edge = edges[(i // 2) % 16]
        center = struct.unpack('<Q', struct.pack('<d', edge))[0]
        return sign | (center + ((i // 32) % 1024) - 512)
    if i < 49152:
        return sign | (0x7ff0000000000000 + ((i % 8192 // 2) << 40))
    mixed = ((i + 1) * 0x9e3779b97f4a7c15) & ((1 << 64) - 1)
    return mixed ^ (mixed >> 27)


def expected(i, forms, mutant):
    rounding = {'rni': round, 'rzi': math.trunc, 'rmi': math.floor, 'rpi': math.ceil}
    value = struct.unpack('<d', struct.pack('<Q', source_word(i)))[0]
    result = []
    for j, form in enumerate(forms):
        if mutant and j in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(j)]]
        _, mode, destination, _ = form.split('.')
        width = int(destination[1:])
        signed = destination[0] == 's'
        low = -(1 << (width - 1)) if signed else 0
        high = (1 << (width - signed)) - 1
        if math.isnan(value):
            sentinel = 1 << (width - 1)
            integral = 0 if mutant and j == 8 else -sentinel if signed else sentinel
        elif value <= low:
            integral = low
        elif value >= high:
            integral = high
        else:
            integral = rounding[mode](value)
        result.append(integral & 0xffff)
    return tuple(result)
