# SPDX-License-Identifier: Apache-2.0
"""Generate register-addressed kernel entry parameter loads."""

from itertools import product
from pathlib import Path
import sys

FIELDS = ('b8', 'u8', 's8', 'b16', 'u16', 's16', 'b32', 'u32', 's32', 'f32',
          'b64', 'u64', 's64', 'f64', 'b128')
ROWS = 8
RECORD = 16


def opcodes():
    for qual, space, count, field in product(('', '.weak'), ('param', 'param::entry'),
                                             (1, 2, 4), FIELDS):
        if count * int(field[1:]) <= 128:
            vec = '' if count == 1 else f'.v{count}'
            yield f'ld{qual}.{space}{vec}.{field}'


def layout(op):
    width = int(op.rsplit('.', 1)[1][1:]) // 8
    return (8, 2) if width == 16 else (width, 4 if '.v4.' in op else 2 if '.v2.' in op else 1)


def generate(path):
    ops = list(opcodes())
    lines = []
    for slot, op in enumerate(ops):
        width, count = layout(op)
        kind, ctype = ('l', 'uint64_t') if width == 8 else ('r', 'uint32_t')
        kind, ctype = {'f32': ('f', 'float'), 'f64': ('d', 'double')}.get(op.rsplit('.', 1)[1], (kind, ctype))
        values = ', '.join(f'%{n}' for n in range(count))
        data = '{' + values + '}' if count > 1 else values
        outputs = ', '.join(f'"={kind}"(v[{i}])' for i in range(count))
        asm = f'{op} {data}, [%{count}];'
        if op.endswith('.b128'):
            asm = f'{{ .reg .b128 bits; {op} bits, [%{count}]; mov.b128 {data}, bits; }}'
        lines += [f'case {slot}: {{', f'  {ctype} v[{count}];',
                  f'  asm volatile("{asm}" : {outputs} : "l"(offset) : "memory");',
                  '  memcpy(out.bytes, v, sizeof(v));', '  break;', '}']
    path.write_text('\n'.join(lines) + '\n')
    path.with_name('count.inc').write_text(f'constexpr unsigned cases = {len(ops)};\n')


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
