# SPDX-License-Identifier: Apache-2.0
"""Search exact integer-valued BF16 encodings, including 2**64."""
from bisect import bisect_left
from check import MUTATED, REPLACEMENTS

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1
VALUES = [(0, 0)]
for exponent in range(65):
    for fraction in range(128):
        significand = 128 + fraction
        numerator = significand << exponent
        value, remainder = divmod(numerator, 128)
        if not remainder:
            VALUES.append((value, ((127 + exponent) << 7) + fraction))
MAGNITUDES, WORDS = zip(*VALUES)


def operands(i):
    mixed = ((i + 1) * 0x9e3779b97f4a7c15) & MASK64
    shift = max(0, ((i // 512) % 64) - 7)
    midpoint = (128 + (i // 4) % 128) * (2**shift) + (2**shift // 2)
    edge = midpoint + i % 4 - 1
    if i >= 32768:
        large, small = mixed ^ (mixed >> 27), mixed >> 32
    else:
        large, small = edge, edge >> max(0, shift - 23)
    sign = -1 if i & 0x100 else 1
    return {32: sign * (small & MASK32) & MASK32, 64: sign * large & MASK64}


def encode(value, mode):
    sign = value < 0
    magnitude = abs(value)
    hi = bisect_left(MAGNITUDES, magnitude)
    word = WORDS[hi]
    if MAGNITUDES[hi] != magnitude:
        lower_word = WORDS[hi - 1]
        lower, upper = magnitude - MAGNITUDES[hi - 1], MAGNITUDES[hi] - magnitude
        choose_high = (lower > upper or (lower == upper and lower_word % 2 == 1)
                       if mode == 'rn' else (mode == 'rm' and sign) or (mode == 'rp' and not sign))
        if not choose_high:
            word = lower_word
    return word | (0x8000 if sign else 0)


def expected(i, forms, mutant):
    source_words = operands(i)
    result = []
    for j, form in enumerate(forms):
        if mutant and j in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(j)]]
        _, mode, _, source = form.split('.')
        width = int(source[1:])
        value = source_words[width]
        if source[0] == 's' and value >= (1 << (width - 1)):
            value -= 1 << width
        result.append(encode(value, mode))
    return tuple(result)
