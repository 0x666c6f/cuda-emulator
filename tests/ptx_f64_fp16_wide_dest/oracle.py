# SPDX-License-Identifier: Apache-2.0
"""Independent reference using a sorted table of representable values."""
import bisect
import math
import struct

FLOAT = struct.Struct('<d')
BITS = struct.Struct('<Q')


def layout(fraction, bias):
    unit = 1 << fraction
    infinity = (2 * bias + 1) * unit
    values = []
    for code in range(infinity):
        exponent, remainder = divmod(code, unit)
        mantissa = remainder + (unit if exponent else 0)
        values.append(math.ldexp(mantissa, max(1, exponent) - bias - fraction))
    # Virtual even successor to the largest finite encoding, used for overflow ties.
    values.append(math.ldexp(1, bias + 1))
    return values, infinity


LAYOUTS = {kind: layout(fraction, bias)
           for kind, fraction, bias in [('f16', 10, 15), ('bf16', 7, 127)]}


def row_input(index, kind):
    values, infinity = LAYOUTS[kind]
    if index >= 262144:
        raw = (0, 1, 2, 0x000fffffffffffff, 0x0010000000000000,
               0x0010000000000001, 0x3fefffffffffffff, 0x3ff0000000000000,
               0x3ff0000000000001, 0x7fefffffffffffff, 0x7ff0000000000000,
               0x7ff0000000000001, 0x7ff0023456789abc, 0x7ff7ffffffffffff,
               0x7ff8000000000000, 0x7ff9876543210fed)[index & 15]
        sign = ((index >> 4) & 1) << 15
        if raw == 0x7ff0000000000000:
            return None, infinity, sign
        if raw > 0x7ff0000000000000:
            fraction = 10 if kind == 'f16' else 7
            code = infinity | (1 << (fraction - 1)) | ((raw >> (52 - fraction)) & ((1 << fraction) - 1))
            return None, code, sign
        return FLOAT.unpack(BITS.pack(raw))[0], 0, sign
    code = index & 32767
    phase = index >> 16
    if code >= infinity:
        return None, code, index & 32768
    magnitude = values[code]
    if phase:
        midpoint = (values[code] + values[code + 1]) / 2
        magnitude = midpoint if phase == 2 else math.nextafter(midpoint, 0 if phase == 1 else math.inf)
    return magnitude, code, index & 32768


def quantize(row, form):
    _, mode, *policy, kind, _ = form.split('.')
    values, infinity = LAYOUTS[kind]
    magnitude, code, sign = row
    if magnitude is None:
        if code == infinity:
            rounded = sign | infinity
        else:
            quiet = 512 if kind == 'f16' else 64
            rounded = sign | quiet | code
    else:
        high = bisect.bisect_left(values, magnitude)
        if high >= infinity and magnitude >= values[-1]:
            overflow = mode == 'rn' or mode == 'rp' and not sign or mode == 'rm' and sign
            rounded = sign | (infinity if overflow else infinity - 1)
        elif values[high] == magnitude:
            rounded = sign | high
        elif mode == 'rn':
            midpoint = (values[high - 1] + values[high]) / 2
            rounded = sign | (high if magnitude > midpoint or (magnitude == midpoint and high % 2 == 0) else high - 1)
        elif mode == 'rp' and not sign or mode == 'rm' and sign:
            rounded = sign | high
        else:
            rounded = sign | (high - 1)
    if not policy:
        return rounded
    if rounded & 32768 or rounded > infinity:
        return 0
    return min(rounded, 0x3c00)


from check import MUTATED, REPLACEMENTS


def expected(index, forms, mutant):
    row = row_input(index, 'f16')
    return tuple(quantize(row, (forms[REPLACEMENTS[MUTATED.index(i)]]
                               if mutant and i in MUTATED else form).split('@')[0])
                 for i, form in enumerate(forms))
