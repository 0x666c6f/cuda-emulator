# SPDX-License-Identifier: Apache-2.0
from check import MUTATED, REPLACEMENTS

EDGES = (0, 1, 126, 127, 128, 254, 255, 256, (1 << 64) - 1,
         (1 << 64) - 128, (1 << 64) - 129, 1 << 63)


def expected(index, forms, mutant):
    word = ((index * 40503 + 17) & 65535) << 16 | index
    if index < len(EDGES):
        wide = EDGES[index]
    elif index < 32768:
        wide = (index - 16384) % (1 << 64)
    else:
        wide = ((index * 0x9e3779b9) & 0xffffffff) << 32 | word
    out = []
    for i, form in enumerate(forms):
        if mutant and i in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(i)]]
        _, _, dest, src = form.split('.')
        sbits = int(src[1:])
        dbits = int(dest[1:])
        start = -(1 << (sbits - 1)) if src[0] == 's' else 0
        low = -(1 << (dbits - 1)) if dest[0] == 's' else 0
        high = low + (1 << dbits) - 1
        value = ((wide if sbits == 64 else index) - start) % (1 << sbits) + start
        out.append(min(high, max(low, value)) % (1 << 32))
    return tuple(out)
