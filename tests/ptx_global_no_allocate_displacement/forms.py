"""Generate the signed displacement matrix for coherent no-allocate accesses."""

from itertools import product
from pathlib import Path
import sys

SUFFIXES = ('b8', 'b16', 'b32', 'b64', 'b128', 'v4.b64')
OFFSETS = (('+1', 1), ('+-0x21', -33), ('+2147483647', 2147483647), ('+-2147483648', -2147483648))


def opcodes():
    for direction in ('ld', 'st'):
        for hint, prefetch in product(('', '.L2::cache_hint'),
                                      ('', '.L2::256B') if direction == 'ld' else ('',)):
            stem = f'{direction}.global.L1::no_allocate{hint}{prefetch}.'
            for shape in SUFFIXES:
                yield stem + shape
            if direction == 'ld' and (hint or prefetch):
                yield stem + 'v4.u32'


def layout(op):
    width = int(op.rsplit('.', 1)[1][1:]) // 8
    return (8, 2) if width == 16 else (width, 4 if '.v4.' in op else 1)


def cases():
    return [(op, suffix, step) for op in opcodes() for suffix, step in OFFSETS]


def generate(path):
    lines = []
    for slot, (op, suffix, step) in enumerate(cases()):
        width, count = layout(op)
        load = op.startswith('ld.')
        policy = '.L2::cache_hint' in op
        packed = op.endswith('.b128')
        address = f'[%{count if load else 0}{suffix}]'
        extra = f', %{count + 1}' if policy else ''
        number = 0 if load else 1
        values = ', '.join(f'%{n + number}' for n in range(count))
        data = '{' + values + '}' if count > 1 else values
        k, ctype = ('l', 'uint64_t') if width == 8 else ('r', 'uint32_t')
        operands = ', '.join(f'"{("=" if load else "") + k}"(v[{i}])' for i in range(count))
        inputs = ['"l"(base)'] + ([operands] if not load else []) + (['"l"(policy)'] if policy else [])
        lines += [f'case {slot}: {{',
                  f'  uint64_t base = uint64_t(uintptr_t(tile.bytes + 32)) - uint64_t({step}ll);',
                  f'  {ctype} v[{count}];']
        if slot in (0, len(cases()) - 1):
            lines.append(f'  if (fault == {1 if slot == 0 else 2}) base += 32;')
        if not load:
            lines.extend(f'  v[{i}] = {ctype}(payload(row, {slot}, {i}));' for i in range(count))
        asm = f'{op} {data}, {address}{extra};' if load else f'{op} {address}, {data}{extra};'
        if packed:
            asm = (f'{{ .reg .b128 bits; {op} bits, {address}{extra}; mov.b128 {data}, bits; }}' if load else
                   f'{{ .reg .b128 bits; mov.b128 bits, {data}; {op} {address}, bits{extra}; }}')
        lines += [f'  asm volatile("{asm}" : {operands if load else ""} : {", ".join(inputs)} : "memory");',
                  '  memcpy(out.bytes, v, sizeof(v));' if load else '  out = tile;',
                  '  break;', '}']
    path.write_text('\n'.join(lines) + '\n')
    path.with_name('count.inc').write_text(f'constexpr unsigned cases = {len(cases())};\n')


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
