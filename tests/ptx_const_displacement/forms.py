"""Generate constant-memory loads with two address widths and both signs."""

from itertools import product
from pathlib import Path
import sys

FIELDS = ('b8', 'u8', 's8', 'b16', 'u16', 's16', 'b32', 'u32', 's32', 'f32',
          'b64', 'u64', 's64', 'f64', 'b128')
OFFSETS = (('+17', 17), ('+-0x11', -17))


def opcodes():
    for count, field in product((1, 2, 4), FIELDS):
        if count * int(field[1:]) <= 128:
            vec = '' if count == 1 else f'.v{count}'
            yield f'ld.const{vec}.{field}'


def layout(op):
    width = int(op.rsplit('.', 1)[1][1:]) // 8
    return (8, 2) if width == 16 else (width, 4 if '.v4.' in op else 2 if '.v2.' in op else 1)


def cases():
    return [(op, suffix, step, bits) for op in opcodes()
            for bits in (32, 64) for suffix, step in OFFSETS]


def generate(path):
    lines = []
    for slot, (op, suffix, step, bits) in enumerate(cases()):
        width, count = layout(op)
        kind, ctype = ('l', 'uint64_t') if width == 8 else ('r', 'uint32_t')
        kind, ctype = {'f32': ('f', 'float'), 'f64': ('d', 'double')}.get(op.rsplit('.', 1)[1], (kind, ctype))
        addr_kind = 'r' if bits == 32 else 'l'
        address = f'[%{count}{suffix}]'
        values = ', '.join(f'%{n}' for n in range(count))
        data = '{' + values + '}' if count > 1 else values
        outputs = ', '.join(f'"={kind}"(v[{i}])' for i in range(count))
        lines += [f'case {slot}: {{',
                  f'  uint{bits}_t base = uint{bits}_t(offset) - uint{bits}_t({step});',
                  f'  {ctype} v[{count}];']
        if slot in (0, len(cases()) - 1):
            lines.append(f'  if (fault == {1 if slot == 0 else 2}) base += 32;')
        asm = f'{op} {data}, {address};'
        if op.endswith('.b128'):
            asm = f'{{ .reg .b128 bits; {op} bits, {address}; mov.b128 {data}, bits; }}'
        lines += [f'  asm volatile("{asm}" : {outputs} : "{addr_kind}"(base) : "memory");',
                  '  memcpy(out.bytes, v, sizeof(v));',
                  '  break;', '}']
    path.write_text('\n'.join(lines) + '\n')
    path.with_name('count.inc').write_text(f'constexpr unsigned cases = {len(cases())};\n')


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
