# SPDX-License-Identifier: Apache-2.0
from check import MUTATED, REPLACEMENTS


def expected(index, forms, mutant):
    a = ((index * 40503 + 17) & 65535) << 16 | index
    b = ((index * 16927 + 43981) & 65535) << 16 | ((index << 8) | (index >> 8)) & 65535
    result = []
    for i, form in enumerate(forms):
        if mutant and i in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(i)]]
        op,ty = form.split('.')
        width = int(ty[1:].split('x')[0])
        modulus = 1 << width
        word = 0
        for bit in range(0, 32, width):
            left = (a >> bit) % modulus
            right = (b >> bit) % modulus
            if op == 'neg':
                value = 127 if mutant and left == 128 else -left
            else:
                value = left + right if op == 'add' else left - right
            word |= (value % modulus) << bit
        result.append(word)
    return tuple(result)
