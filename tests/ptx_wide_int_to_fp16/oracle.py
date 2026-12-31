# SPDX-License-Identifier: Apache-2.0
"""Find adjacent exact FP16 encodings and compare integer distances."""
from bisect import bisect_left
import struct
from check import MUTATED, REPLACEMENTS

ENDPOINTS = (0, 1, 65503, 65504, 65505, 65519, 65520, 65521,
             65535, 65536, 0x7fffffff, 0x80000000,
             0xffffffff, 0x7fffffffffffffff, 0x8000000000000000, 0xffffffffffffffff)
DATA = tuple((v, w) for w in range(0x7c00)
             if (v := struct.unpack('<e', struct.pack('<H', w))[0]).is_integer())
VALUES, WORDS = zip(*[(int(v), w) for v, w in DATA], (65536, 0x7c00))


def operand(i, fmt):
    width = int(fmt[1:])
    if i < 32:
        sample = ENDPOINTS[i % 16]
    elif i < 32768:
        sample = 2 * i + (i // 1024) % 2
    elif i < 49152:
        sample = 57344 + i % 8192
    else:
        mixed = ((i + 1) * 0x9e3779b97f4a7c15) % 2**64
        sample = mixed ^ (mixed // 2**27)
    if fmt[0] == 's' and i & (16 if i < 32 else 128):
        sample = -sample
    value = sample % 2**width
    if fmt[0] == 's' and value >= 2**(width - 1):
        value -= 2**width
    return value


def encode(value, mode):
    negative = value < 0
    magnitude = abs(value)
    hi = min(bisect_left(VALUES, magnitude), len(VALUES)-1)
    if magnitude == VALUES[hi] and magnitude < 65536:
        word = WORDS[hi]
    else:
        lo = hi - 1
        if mode == 'rn':
            lower, upper = magnitude - VALUES[lo], VALUES[hi] - magnitude
            up = lower > upper or (lower == upper and WORDS[lo] % 2 == 1)
        else:
            up = (mode == 'rm' and negative) or (mode == 'rp' and not negative)
        word = WORDS[hi if up else lo]
    return word | (0x8000 if negative else 0)


def expected(i, forms, mutant):
    result = []
    for j, form in enumerate(forms):
        if mutant and j in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(j)]]
        _, mode, _, source = form.split('.')
        result.append(encode(operand(i, source), mode))
    return tuple(result)
