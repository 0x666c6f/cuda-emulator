# SPDX-License-Identifier: Apache-2.0
"""Compute conversion and extension directly with Python integers."""

BOUNDARIES = (0, 1, 127, 128, 255, 256, 32767, 32768, 65535, 65536,
              0x7fffffff, 0x80000000, 0xffffffff)


def expected(index, forms, mutant):
    if index < len(BOUNDARIES):
        word = BOUNDARIES[index]
    else:
        word = (index - 16384 if index < 32768 else index * 0x9e3779b9) % (1 << 32)
    result = []
    for form in forms:
        if mutant and form == 'cvt.s8.s32@r':
            form = 'cvt.u8.s32@r'
        if mutant and form == 'cvt.sat.u16.u32@l':
            form = 'cvt.u16.u32@l'
        opcode, width = form.split('@')
        _, *options, dest, source = opcode.split('.')
        value = word - (1 << 32) if source == 's32' and word >= (1 << 31) else word
        bits = int(dest[1:])
        signed = dest.startswith('s')
        low = -(1 << (bits - 1)) if signed else 0
        high = low + (1 << bits) - 1
        narrow = min(high, max(low, value)) if options else (value - low) % (1 << bits) + low
        result.append(narrow % (1 << (32 if width == 'r' else 64)))
    return tuple(result)
