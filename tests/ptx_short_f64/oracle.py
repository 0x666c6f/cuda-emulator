# SPDX-License-Identifier: Apache-2.0
"""Decode exact dyadics in binary64, and verify NaN bits separately."""
import math
import struct

FLOAT = struct.Struct('<d')
BITS = struct.Struct('<Q')


def widen(source, fraction, bias, sat=False, lose_payload=False):
    sign, magnitude = divmod(source, 32768)
    integer, mantissa = divmod(magnitude, 1 << fraction)
    if integer == 2 * bias + 1 and mantissa:
        if sat:
            return 0
        payload = 0 if lose_payload else mantissa << (52 - fraction)
        return sign << 63 | 0x7ff8000000000000 | payload
    if integer == 2 * bias + 1:
        value = math.inf
    else:
        coefficient = (1 << fraction if integer else 0) + mantissa
        value = math.ldexp(coefficient, max(1, integer) - bias - fraction)
    value = -value if sign else value
    if sat:
        value = max(0., min(value, 1.))
    return BITS.unpack(FLOAT.pack(value))[0]


def expected(index, forms, mutant):
    return (widen(index, 10, 15), widen(index, 10, 15, not mutant),
            widen(index, 7, 127, lose_payload=mutant))
