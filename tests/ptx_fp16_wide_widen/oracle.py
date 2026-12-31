# SPDX-License-Identifier: Apache-2.0
import math
import struct
from check import MUTATED


def expected(index, forms, mutant):
    answer = []
    for i, form in enumerate(forms):
        opcode, _ = form.split('@')
        _, *modes, target, _ = opcode.split('.')
        word = (index * 40503 + 17) & 0xffff if mutant and i == MUTATED[1] else index
        value, = struct.unpack('<e', struct.pack('<H', word))
        sat = 'sat' in modes and not (mutant and i == MUTATED[0])
        if sat:
            value = 0.0 if math.isnan(value) or word & 0x8000 else min(value, 1.0)
        if math.isnan(value):
            if target == 'f32':
                result = 0x7fffffff
            else:
                result = ((word >> 15) << 63) | 0x7ff8000000000000 | ((word & 1023) << 42)
        elif target == 'f32':
            result, = struct.unpack('<I', struct.pack('<f', value))
        else:
            result, = struct.unpack('<Q', struct.pack('<d', value))
        answer.append(result)
    return tuple(answer)
