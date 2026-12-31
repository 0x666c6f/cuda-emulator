"""Generate literal CUDA asm and the stable raw-record order."""

import itertools
from pathlib import Path

TYPES = ('b8', 'u8', 's8', 'b16', 'u16', 's16', 'b32', 'u32', 's32', 'f32',
         'b64', 'u64', 's64', 'f64', 'b128')
GROUPS = tuple(itertools.product(('ld', 'st'), ('', '.volatile'),
                                 ('shared', 'shared::cta'), (32, 64)))
OFFSETS = (('+16', 16), ('+-0x10', -16))
CTYPES = {'r': 'uint32_t', 'l': 'uint64_t', 'f': 'float', 'd': 'double'}


def forms():
    for direction, qualifier, space, bits in GROUPS:
        for count in (1, 2, 4):
            vector = '' if count == 1 else f'.v{count}'
            for field in TYPES:
                if count * int(field[1:]) > 128:
                    continue
                op = f'{direction}{qualifier}.{space}{vector}.{field}'
                for literal, delta in OFFSETS:
                    yield op, bits, literal, delta, count, field


def operation(slot, form):
    op, bits, literal, delta, count, field = form
    load = op.startswith('ld')
    width = int(field[1:]) // 8
    kind = {'f32': 'f', 'f64': 'd'}.get(field, 'r' if width <= 4 else 'l')
    addr = 'r' if bits == 32 else 'l'
    base_index = (2 if width == 16 else count) if load else 0
    address = f'[%{base_index}{literal}]'
    lines = [f'  {{ // Raw slot {slot}: {op} {address}',
             f'    prepare(s, {slot}, gid, {width});',
             f'    auto base = uint{bits}_t(__cvta_generic_to_shared(s + 16 - ({delta})));']
    if slot in FAULTS:
        flag, adjustment = FAULTS[slot]
        operator = "+=" if adjustment > 0 else "-="
        lines.append(f'    if (fault == {flag}) base {operator} {abs(adjustment)};')
    if width == 16:
        if load:
            lines += [
                '    uint64_t lo, hi;',
                f'    asm volatile("{{ .reg .b128 v; {op} v, {address}; mov.b128 {{%0, %1}}, v; }}"',
                f'                 : "=l"(lo), "=l"(hi) : "{addr}"(base) : "memory");',
                f'    out[{slot}] = Record{{{{lo, hi}}}};',
            ]
        else:
            lines += [
                f'    asm volatile("{{ .reg .b128 v; mov.b128 v, {{%1, %2}}; {op} {address}, v; }}"',
                f'                 :: "{addr}"(base), "l"(sample(8, {slot} + gid)),',
                f'                    "l"(sample(8, {slot} + gid + 1)) : "memory");',
            ]
    else:
        operands = ', '.join(f'%{i + int(not load)}' for i in range(count))
        if count > 1:
            operands = '{' + operands + '}'
        ctype = CTYPES[kind]
        if load:
            decl = ', '.join(f'v{i}' for i in range(count))
            constraints = ', '.join(f'"={kind}"(v{i})' for i in range(count))
            values = ', '.join(f'raw(v{i})' for i in range(count))
            lines += [
                f'    {ctype} {decl};',
                f'    asm volatile("{op} {operands}, {address};"',
                f'                 : {constraints} : "{addr}"(base) : "memory");',
                f'    out[{slot}] = Record{{{{{values}}}}};',
            ]
        else:
            constraints = ', '.join(f'"{kind}"(cast<{ctype}>(sample({width}, {slot} + gid + {i})))'
                                    for i in range(count))
            lines += [
                f'    asm volatile("{op} {address}, {operands};"',
                f'                 :: "{addr}"(base), {constraints} : "memory");',
            ]
    if not load:
        lines.append(f'    memcpy(&out[{slot}], s, sizeof(Record));')
    lines.append('  }')
    return '\n'.join(lines)


# Path-level faults. They change only the named slot and must be caught by
# its raw data or guard bytes, independently of every other PTX instruction.
FAULTS = {
    0: (1, 16),     # read from a different 16-byte region
    79: (2, -16),   # negative-offset access lands in the left guard
    624: (3, 16),   # store writes a neighbor instead of the selected bytes
}


def generate(destination):
    rows = list(forms())
    group_size = len(rows) // len(GROUPS)
    source = []
    for group in range(len(GROUPS)):
        first = group * group_size
        source.append(f'NOINLINE void group_{group}(uint8_t* s, Record* out, unsigned gid, int fault) {{')
        for slot in range(first, first + group_size):
            source.append(operation(slot, rows[slot]))
        source.append('}')
    source.append(f'constexpr unsigned slots = {len(rows)};')
    source.append('HD void all_forms(uint8_t* s, Record* out, unsigned gid, int fault) {')
    source.extend(f'  group_{group}(s, out, gid, fault);' for group in range(len(GROUPS)))
    source.append('}')
    destination.write_text('\n'.join(source) + '\n')


if __name__ == '__main__':
    import sys

    generate(Path(sys.argv[1]))
