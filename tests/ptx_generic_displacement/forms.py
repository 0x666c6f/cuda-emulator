"""Generate the signed displacement matrix for generic accesses."""

from itertools import product
from pathlib import Path
import sys

FIELDS = ('b8', 'u8', 's8', 'b16', 'u16', 's16', 'b32', 'u32', 's32', 'f32',
          'b64', 'u64', 's64', 'f64', 'b128')
OFFSETS = (('+17', 17), ('+-0x11', -17))


def opcodes():
    for direction, qualifier, count, field in product(('ld', 'st'), ('', '.volatile'),
                                                       (1, 2, 4, 8), FIELDS):
        bits = int(field[1:])
        if (count * bits <= 128 and count < 8) or (count == 4 and bits == 64) or (count == 8 and bits == 32):
            vec = '' if count == 1 else f'.v{count}'
            yield f'{direction}{qualifier}{vec}.{field}'


def layout(op):
    width = int(op.rsplit('.', 1)[1][1:]) // 8
    return (8, 2) if width == 16 else (width, 8 if '.v8.' in op else 4 if '.v4.' in op else 2 if '.v2.' in op else 1)


def cases():
    return [(op, suffix, step, bits) for op in opcodes()
            for bits in (64,) for suffix, step in OFFSETS]


def generate(path):
    lines = []
    for slot, (op, suffix, step, bits) in enumerate(cases()):
        width, count = layout(op)
        load = op.startswith('ld.')
        packed = op.endswith('.b128')
        address = f'[%{count if load else 0}{suffix}]'
        extra = ''
        number = 0 if load else 1
        values = ', '.join(f'%{n + number}' for n in range(count))
        data = '{' + values + '}' if count > 1 else values
        k, ctype = ('l', 'uint64_t') if width == 8 else ('r', 'uint32_t')
        if op.endswith('.f32'):
            k, ctype = 'f', 'float'
        if op.endswith('.f64'):
            k, ctype = 'd', 'double'
        addr_kind = 'r' if bits == 32 else 'l'
        operands = ', '.join(f'"{("=" if load else "") + k}"(v[{i}])' for i in range(count))
        inputs = [f'"{addr_kind}"(base)'] + ([operands] if not load else [])
        lines += [f'case {slot}: {{',
                  f'  uint{bits}_t base = uint{bits}_t(uintptr_t(tile.bytes + 32)) - uint{bits}_t({step});',
                  f'  {ctype} v[{count}];']
        if slot in (0, len(cases()) - 1):
            lines.append(f'  if (fault == {1 if slot == 0 else 2}) base += 32;')
        if not load:
            lines.extend(f'  v[{i}] = from_bits<{ctype}>(payload(row, {slot}, {i}));' for i in range(count))
        asm = f'{op} {data}, {address}{extra};' if load else f'{op} {address}, {data}{extra};'
        if packed:
            asm = (f'{{ .reg .b128 bits; {op} bits, {address}{extra}; mov.b128 {data}, bits; }}' if load else
                   f'{{ .reg .b128 bits; mov.b128 bits, {data}; {op} {address}, bits{extra}; }}')
        lines += [f'  asm volatile("{asm}" : {operands if load else ""} : {", ".join(inputs)} : "memory");',
                  '  memcpy(out.bytes, v, sizeof(v));' if load else '  out = tile;',
                  '  break;', '}']
    path.write_text('\n'.join(lines) + '\n')
    wide = [f'case {slot}:' for slot, (op, _, _, _) in enumerate(cases())
            if layout(op)[0] * layout(op)[1] == 32]
    path.with_name('wide.inc').write_text('\n'.join(wide + ['  tile = &memory[index];', '  break;']) + '\n')
    path.with_name('count.inc').write_text(f'constexpr unsigned cases = {len(cases())};\n')


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
