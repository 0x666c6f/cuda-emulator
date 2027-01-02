"""Generate one literal CUDA asm case per noncoherent global address variant."""

from itertools import product
from pathlib import Path
import sys

SUFFIXES = ('b8', 'b16', 'b32', 'b64', 'b128', 'v4.b64')
OFFSETS = (('+33', 33), ('+-0x21', -33),
           ('+2147483647', 2147483647), ('+-2147483648', -2147483648))


def opcodes():
    head = 'ld.global.nc'
    out = {head + keep + hint + prefetch + '.' + shape
           for keep, hint, prefetch, shape in product(
               ('', '.L1::evict_first', '.L1::evict_last', '.L1::no_allocate'),
               ('', '.L2::cache_hint'), ('', '.L2::256B'), SUFFIXES)}
    out.update(f'{head}.{shape}' for shape in ('v2.b8', 'v2.b32', 'v4.b32', 'v2.b64'))
    for hint in ('', '.L2::cache_hint'):
        out.update(f'{head}.L1::no_allocate{hint}.L2::256B.{shape}'
                   for shape in ('b32', 'b64', 'v4.u32'))
    out.add(f'{head}.L1::no_allocate.L2::evict_first.L2::256B.v8.b32')
    # Typed spellings that libcu++ and CUB use (#910): every scalar, v2 and v4 type.
    scalar = ('u8', 'u16', 'u32', 'u64', 's8', 's16', 's32', 's64', 'f32', 'f64')
    out.update(f'{head}.{t}' for t in scalar)
    out.update(f'{head}.v2.{t}' for t in scalar)
    out.update(f'{head}.v4.{t}' for t in scalar if t[1:] != '64')
    return sorted(out)


def layout(op):
    fields = op.split('.')
    width = int(fields[-1][1:]) // 8
    count = int(fields[-2][1:]) if fields[-2] in ('v2', 'v4', 'v8') else 1
    return width, count


def cases():
    return [(op, suffix, step) for op in opcodes() for suffix, step in OFFSETS]


def generate(path):
    lines = []
    for slot, (op, suffix, step) in enumerate(cases()):
        width, count = layout(op)
        policy = '.L2::cache_hint' in op
        outputs = 2 if width == 16 else count
        dst = ', '.join(f'%{i}' for i in range(outputs))
        address = f'[%{outputs}{suffix}]'
        extra = f', %{outputs + 1}' if policy else ''
        input_regs = '"l"(base), "l"(policy)' if policy else '"l"(base)'
        lines += [f'case {slot}: {{',
                  f'  uint64_t base = uint64_t(uintptr_t(from)) - uint64_t({step}ll);']
        if slot in (0, len(cases()) - 1):
            operator = '+=' if slot == 0 else '-='
            lines.append(f'  if (fault == {1 if slot == 0 else 2}) base {operator} 32;')
        if width == 16:
            asm = f'{{ .reg .b128 v; {op} v, {address}{extra}; mov.b128 {{{dst}}}, v; }}'
            kind, ctype = 'l', 'uint64_t'
        else:
            if count > 1:
                dst = '{' + dst + '}'
            asm = f'{op} {dst}, {address}{extra};'
            kind, ctype = {'f32': ('f', 'float'), 'f64': ('d', 'double')}.get(
                op.split('.')[-1], ('l', 'uint64_t') if width == 8 else ('r', 'uint32_t'))
        constraints = ', '.join(f'"={kind}"(v[{i}])' for i in range(outputs))
        lines += [f'  {ctype} v[{outputs}];',
                  f'  asm volatile("{asm}" : {constraints} : {input_regs} : "memory");',
                  '  memcpy(out.words, v, sizeof(v));',
                  '  break;', '}']
    path.write_text('\n'.join(lines) + '\n')
    path.with_name('count.inc').write_text(f'constexpr unsigned cases = {len(cases())};\n')


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
