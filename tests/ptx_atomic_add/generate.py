# SPDX-License-Identifier: Apache-2.0
"""Build a case table for the CUDA and emulator compilers from the ISA types."""
from pathlib import Path
import sys


def catalogue():
    # PTX 9.5, scalar and vector add. Naturally aligned, no cache policy.
    for ty, widths in [('f32', (1, 2, 4)), ('f16', (1, 2, 4, 8)), ('bf16', (1, 2, 4, 8)),
                       ('f16x2', (1, 2, 4)), ('bf16x2', (1, 2, 4))]:
        for n in widths:
            for space in ('global', 'shared', ''):
                if n != 1 and space == 'shared':
                    continue
                order = ('.' + space) if space else ''
                qualifiers = [order]
                if n == 1 or space == 'global':
                    qualifiers += ['.relaxed.' + scope + order for scope in ('cta', 'gpu', 'sys')]
                for ftz in ([True, False] if ty == 'f32' else [False]):
                    suffix = '.add' + ('' if ftz else '.noftz') + ('' if n == 1 else f'.v{n}') + '.' + ty
                    spellings = list(qualifiers)
                    if n > 1 and ftz and space == 'global':
                        spellings.extend(('.global.sys', '.global.cta'))
                    for prefix in ('red', 'atom'):
                        for q in spellings:
                            yield prefix + q + suffix, space, ty, n, ftz


def vector(start, n):
    body = ','.join('%' + str(start + k) for k in range(n))
    return body if n == 1 else '{' + body + '}'


def generate(folder):
    cases = []
    code = []
    for op, space, field, n, flush in catalogue():
        atom = op.startswith('atom.')
        count = n if atom else 0
        pointer = '"r"(sm_addr)' if space == 'shared' else '"l"(ptr)'
        dst = vector(0, n) + ',' if atom else ''
        src = vector(count + 1, n)
        val = 'H' if field in ('f16', 'bf16') else ('float' if field == 'f32' else 'U')
        kind = {'H': 'h', 'U': 'r', 'float': 'f'}[val]
        inputs = ', '.join(f'"{kind}"(b[{k}])' for k in range(n))
        outputs = ', '.join(f'"={kind}"(o[{k}])' for k in range(count))
        if atom:
            assign = f'{val} o[{n}];'
            save = 'memcpy(&out.old, o, sizeof(o));'
        else:
            assign, save = '', ''
        lines = [f'case {len(cases)}: {{', f'  {val} b[{n}]; {assign}'.rstrip(),
                 '  memcpy(b, &v.b, sizeof(b));',
                 f'  asm volatile("{op} {dst}[%{count}],{src};"',
                 f'               : {outputs} : {pointer}, {inputs} : "memory");']
        if save:
            lines.append('  ' + save)
        lines += ['  break;', '}']
        code.append('\n'.join(lines))
        bits = 32 if field == 'f32' else 16
        lanes = n * (2 if 'x2' in field else 1)
        cases.append((op, space == 'shared', atom, field.startswith('bf'), bits, lanes, flush))
    assert len(set(c[0] for c in cases)) == len(cases)
    (folder / 'cases.inc').write_text('\n'.join(code) + '\n')
    (folder / 'types.inc').write_text(''.join('{' + ','.join(str(int(v)) for v in c[1:]) + '},\n' for c in cases))
    (folder / 'names.txt').write_text(''.join(c[0] + '\n' for c in cases))
    print(len(cases), 'distinct opcodes')


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
