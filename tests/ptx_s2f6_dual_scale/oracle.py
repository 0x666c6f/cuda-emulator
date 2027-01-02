# SPDX-License-Identifier: Apache-2.0
"""Binary64 dyadic reference. Its exponent range covers every scaled FP32."""
import math
import struct

FLOAT = struct.Struct('<f')
BITS = struct.Struct('<I')


def sample(index):
    if index < 4096:
        cell = index % 256 - 128
        phase = index // 256 % 4
        value = cell if phase == 3 else cell + 0.5
        raw, = BITS.unpack(FLOAT.pack(math.ldexp(value, -6)))
        return raw + (phase == 2) - (phase == 1)
    if index < 4104:
        return (0, 0x80000000, 1, 0x80000001, 0x7f800000,
                0xff800000, 0x7f800001, 0xffc00001)[index - 4096]
    raw = index * 0x9e3779b9 % (1 << 32)
    raw ^= raw >> 16
    raw = raw * 0x85ebca6b % (1 << 32)
    return raw ^ (raw >> 13)


def lane(raw, scale, relu):
    value, = FLOAT.unpack(BITS.pack(raw))
    if scale == 255 or math.isnan(value):
        return 127
    if relu and value < 0:
        return 0
    # Clamp infinities before rounding. Python round is nearest with ties to even.
    units = math.ldexp(value, 133 - scale)
    return (127 if units >= 127 else -128 if units <= -128 else round(units)) & 255


def expected(index, forms, mutant):
    peer = (index * 40503 + 197) % 65536
    scales = (index * 48109 + 2347) % 65536
    high, low = divmod(scales, 256)
    fp, bf = (sample(peer), sample(index)), (peer << 16, index << 16)
    return (
        lane(fp[0], low if mutant else high, False) * 256 + lane(fp[1], high if mutant else low, False),
        lane(fp[0], high, True) * 256 + lane(fp[1], low, True),
        lane(bf[0], high, False) * 256 + lane(bf[1], low, False),
        lane(bf[0], high, not mutant) * 256 + lane(bf[1], low, not mutant),
    )
