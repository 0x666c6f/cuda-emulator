# SPDX-License-Identifier: Apache-2.0
"""Emit the same explicit arithmetic instructions for the device and inline pass."""
from pathlib import Path
import sys

MODES = [('rn', 'Nearest'), ('rz', 'Zero'), ('rm', 'MinInf'), ('rp', 'PosInf')]
KINDS = {'f32': ('float', 'f'), 'f32x2': ('L', 'l'), 'f64': ('double', 'd')}
LEGACY = ('add', 'sub', 'mul', 'fma')
ARITY = {'add': 2, 'sub': 2, 'mul': 2, 'fma': 3, 'mad': 3, 'div': 2, 'rcp': 1, 'sqrt': 1}


def cases():
    for m, _ in MODES:
        for op in ARITY:
            yield f'{op}.{m}.f64'
            for ftz in ['', '.ftz']:
                yield f'{op}.{m}{ftz}.f32'
                if op in LEGACY or op == 'mad':
                    yield f'{op}.{m}{ftz}.sat.f32'
                if op in LEGACY:
                    yield f'{op}.{m}{ftz}.f32x2'


def invocation(mnemonic, indices, reg, typ):
    args = ','.join('%' + str(j) for j in range(len(indices) + 1))
    inputs = ', '.join(f'"{reg}"({reg}{k})' for k in indices)
    return (f'  {{ {typ} out; asm volatile("{mnemonic} {args};" : "={reg}"(out) : {inputs});'
            ' put(p, out); }')


def generate(work):
    raw, native, control = [], [], []
    offsets, columns = {}, []
    at = 0
    for op in cases():
        name, kind = op.split('.')[0], op.split('.')[-1]
        typ, reg = KINDS[kind]
        raw.append(invocation(op, range(ARITY[name]), reg, typ))
        offsets[op] = at
        at += 1 if kind == 'f32' else 2
    for m, mode in MODES:
        for name in LEGACY:
            call = name if name == 'fma' else 'd' + name
            args = ', '.join('d' + str(j) for j in range(ARITY[name]))
            native.append(f'  put(p, {call}({args}, cudaRound{mode}));')
            j = offsets[f'{name}.{m}.f64']
            columns.extend([j, j + 1])
    quotient = []
    for m, _ in MODES:
        for name in LEGACY + ('mad',):
            control.append(invocation(f'{name}.{m}.f64', range(ARITY[name]), 'd', 'double'))
        quotient.append(invocation(f'div.{m}.f64', [0, 1], 'd', 'double'))
    for name, lines in [('arithmetic', raw), ('native', native), ('combination', control), ('quotient', quotient)]:
        (work / (name + '.inc')).write_text('\n'.join(lines) + '\n')
    (work / 'counts.h').write_text(f'constexpr unsigned width = {at}, native_width = {len(columns)}, '
                                   f'combo_width = {2 * len(control)};\n')
    return offsets, at, columns


if __name__ == '__main__':
    data, width, compare = generate(Path(sys.argv[1]))
    print(len(data), 'spellings,', width, 'output words per row,', len(compare), 'native words')
