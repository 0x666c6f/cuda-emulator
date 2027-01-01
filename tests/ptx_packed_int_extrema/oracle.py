# SPDX-License-Identifier: Apache-2.0
from check import MUTATED, REPLACEMENTS


def expected(index, forms, mutant):
    a = ((index * 40503 + 17) & 65535) << 16 | index
    b = ((index * 16927 + 43981) & 65535) << 16 | ((index << 8) | (index >> 8)) & 65535
    result = []
    for i, form in enumerate(forms):
        if mutant and i in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(i)]]
        op, *policy, ty = form.split('.')
        width = int(ty[1:].split('x')[0])
        modulus = 1 << width
        offset = modulus // 2 if ty.startswith('s') else 0
        word = 0
        for bit in range(0, 32, width):
            left = ((a >> bit) + offset) % modulus - offset
            right = ((b >> bit) + offset) % modulus - offset
            selected = min(left, right) if op == 'min' else max(left, right)
            if policy:
                selected = max(0, selected)
            word |= (selected % modulus) << bit
        result.append(word)
    return tuple(result)
