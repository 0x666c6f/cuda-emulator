# SPDX-License-Identifier: Apache-2.0
"""Decode E2M1 as binary64, multiply by the scale, and quantize by BF16 spacing."""
import math


def lane(code, scale, relu, saturate):
    sign, magnitude = divmod(code, 8)
    if scale == 255:
        return 0x7fff
    if relu and sign:
        return 0
    exponent, fraction = divmod(magnitude, 2)
    fp4 = math.ldexp((1 + fraction / 2) if exponent else fraction / 2,
                     max(1, exponent) - 1)
    exact = fp4 * math.ldexp(1.0, scale - 127)
    if exact >= math.ldexp(1.0, 128):
        rounded = 0x7f7f if saturate else 0x7f80
    elif exact < math.ldexp(1.0, -126):
        rounded = round(math.ldexp(exact, 133))
    else:
        fraction, exponent = math.frexp(exact)
        rounded = (exponent + 125) * 128 + round(fraction * 256)
    return (sign << 15) | rounded


def expected(i, forms, mutant):
    low_scale, bits = divmod(i, 256)
    high_scale = (73 * low_scale + 17 * bits + 27) % 256
    codes = divmod(bits, 16)
    result = []
    for j, form in enumerate(forms):
        scales = (low_scale, high_scale) if mutant and j == 0 else (high_scale, low_scale)
        relu = '.relu' in form and not (mutant and j == 3)
        sat = '.satfinite' in form
        high, low = (lane(code, scale, relu, sat) for code, scale in zip(codes, scales))
        result.append((high << 16) | low)
    return tuple(result)
