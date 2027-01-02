# SPDX-License-Identifier: Apache-2.0
from check import MUTATED, REPLACEMENTS


def expected(index, forms, mutant):
    results = []
    for column, form in enumerate(forms):
        if mutant and column in MUTATED:
            form = forms[REPLACEMENTS[MUTATED.index(column)]]
        opcode, _ = form.split('@')
        _, *options, dest, source = opcode.split('.')
        width = int(source[1:])
        offset = 1 << (width - 1) if source.startswith('s') else 0
        value = (index + offset) % (1 << width) - offset
        if options:
            value = max(0, value)
        results.append(value % (1 << int(dest[1:])))
    return tuple(results)
