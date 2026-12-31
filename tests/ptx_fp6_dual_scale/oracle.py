# SPDX-License-Identifier: Apache-2.0
"""Binary64 dyadic multiplication followed by independent BF16 quantization."""
import math


def widen(code, scale, kind, relu, saturate):
    magnitude, sign = code % 32, code // 32
    fraction, bias = (3, 1) if kind == 'e2m3x2' else (2, 3)
    if scale == 255:
        return 32767
    if relu and sign:
        return 0
    exponent, payload = divmod(magnitude, 1 << fraction)
    significand = ((1 << fraction) if exponent else 0) + payload
    power = (exponent or 1) - bias - fraction
    exact = (
        math.ldexp(significand, power) * math.ldexp(1, scale - 127))
    if exact >= math.ldexp(1, 128):
        rounded = 0x7f7f if saturate else 0x7f80
    elif exact < math.ldexp(1, -126):
        rounded = round(math.ldexp(exact, 133))
    else:
        normalized, exponent = math.frexp(exact)
        rounded = (exponent + 125) * 128 + round(normalized * 256)
    return (sign << 15) | rounded


def expected(index, forms, mutant):
    peer = (index * 40503 + 197) % 65536
    results = []
    for column, form in enumerate(forms):
        kind = form.split('.')[-1]
        scales = (peer >> 8, index >> 8)
        if mutant and column == 0:
            scales = scales[::-1]
        sat = '.satfinite' in form and not (mutant and column == 6)
        relu = '.relu' in form
        high = widen(peer & 63, scales[0], kind, relu, sat)
        low = widen(index & 63, scales[1], kind, relu, sat)
        results.append(high << 16 | low)
    return tuple(results)
