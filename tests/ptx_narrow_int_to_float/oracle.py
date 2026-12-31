# SPDX-License-Identifier: Apache-2.0
"""Decode exact integer register bits, then compare host IEEE encodings."""
import struct
from check import MUTATED, REPLACEMENTS


def expected(raw, forms, mutant):
    result = []
    for i, form in enumerate(forms):
        if mutant and i in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(i)]]
        _, _, *modifiers, dest, source = form.split('.')
        width = int(source[1:])
        value = raw % (1 << width)
        if source[0] == 's' and value >= (1 << (width - 1)):
            value -= 1 << width
        if modifiers:
            value = max(0, min(1, value))
        packed = struct.pack('<f' if dest == 'f32' else '<d', value)
        result.append(int.from_bytes(packed, 'little'))
    return tuple(result)
