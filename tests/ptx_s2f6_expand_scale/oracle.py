# SPDX-License-Identifier: Apache-2.0
"""Independent scaled dyadic computation using binary64."""
import math


def lane(code, scale, relu, saturate):
    if scale == 255:
        return 0x7fff
    value = int.from_bytes(bytes([code]), 'little', signed=True) / 64
    if relu and value < 0:
        return 0
    sign = 32768 if value < 0 else 0
    exact = abs(value * math.ldexp(1, scale - 127))
    if exact >= math.ldexp(1, 128):
        rounded = 0x7f7f if saturate else 0x7f80
    elif exact < math.ldexp(1, -126):
        rounded = round(math.ldexp(exact, 133))
    else:
        normalized, exponent = math.frexp(exact)
        rounded = (exponent + 125) * 128 + round(normalized * 256)
    return sign | rounded


def expected(index, forms, mutant):
    peer = (index * 40503 + 197) % 65536
    results = []
    for column, form in enumerate(forms):
        scales = (peer >> 8, index >> 8)
        if mutant and column == 0:
            scales = scales[::-1]
        saturate = '.satfinite' in form
        relu = '.relu' in form and not (mutant and column == 3)
        high = lane(peer & 255, scales[0], relu, saturate)
        low = lane(index & 255, scales[1], relu, saturate)
        results.append(high << 16 | low)
    return tuple(results)
