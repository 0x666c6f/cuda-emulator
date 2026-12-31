# SPDX-License-Identifier: Apache-2.0
"""Decode exact binary32 values into binary64 and round to the integer range."""
import math
import struct
from check import MUTATED, REPLACEMENTS


def source_word(i):
    sign = (i % 2) << 31
    if i < 0x4000:
        return sign | ((i // 2) * 1025)
    if i < 0x8000:
        centers = (0, 0x007fffff, 0x00800000, 0x3f000000,
                   0x46ffff00, 0x47000000, 0x477fff00, 0x47800000)
        center = centers[(i // 2) % 8]
        delta = (i // 16) % 1024 - 512
        return sign | (center + delta if center else delta + 512)
    if i < 0xc000:
        return sign | (0x7f800000 + (i % 0x4000 // 2) * 1024)
    mixed = (i * 0x9e3779b9) & 0xffffffff
    return mixed ^ (mixed >> 15)


def expected(i, forms, mutant):
    rounding = {'rni': round, 'rzi': math.trunc, 'rmi': math.floor, 'rpi': math.ceil}
    word = source_word(i)
    number = struct.unpack('<f', struct.pack('<I', word))[0]
    subnormal = word & 0x7fffffff < 0x00800000
    result = []
    for j, form in enumerate(forms):
        if mutant and j in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(j)]]
        _, mode, *modifiers, dest, _ = form.split('.')
        x = 0.0 if subnormal and 'ftz' in modifiers else number
        lower, upper = (-32768, 32767) if dest == 's16' else (0, 65535)
        if math.isnan(x):
            rounded = 0
        elif x <= lower:
            rounded = lower
        elif x >= upper:
            rounded = upper
        else:
            rounded = rounding[mode](x)
        result.append(rounded & 65535)
    return tuple(result)
