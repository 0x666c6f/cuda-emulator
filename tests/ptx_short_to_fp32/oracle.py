# SPDX-License-Identifier: Apache-2.0
"""Compare binary16 decoding and BF16 bit placement with native FP32 words."""
import math
import struct
from check import MUTATED, REPLACEMENTS


def expected(raw, forms, mutant):
    answer = []
    for i, form in enumerate(forms):
        if mutant and i in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(i)]]
        _, *modes, _, source = form.split('.')
        if source == 'bf16':
            word = raw << 16
            if 'ftz' in modes:
                magnitude = raw & 0x7fff
                if magnitude > 0x7f80:
                    word = 0x7fffffff
                elif magnitude < 0x80:
                    word &= 0x80000000
        else:
            val = struct.unpack('<e', struct.pack('<H', raw))[0]
            if 'sat' in modes:
                val = 0.0 if math.isnan(val) else max(0.0, min(1.0, val))
            word = 0x7fffffff if math.isnan(val) else struct.unpack('<I', struct.pack('<f', val))[0]
        answer.append(word)
    return tuple(answer)
