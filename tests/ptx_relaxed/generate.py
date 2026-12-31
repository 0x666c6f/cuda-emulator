# SPDX-License-Identifier: Apache-2.0
"""Emit a literal relaxed access in each case of execute()."""
from pathlib import Path
import re
import sys


def names():
    for scope in ('cta', 'cluster', 'gpu', 'sys'):
        for family, fields in [
            ('ld', 'b16 u16 s16 b32 f32 u32 s32 b64 f64 u64 s64 b128'),
            ('st', 'b16 b32 b64 b128'), ('atom.cas', 'b32 b64 b128'),
            ('atom.exch', 'b32 b64 b128'), ('atom.add', 'f32 f64 u32 u64 s32'),
            ('atom.and', 'b32 b64'), ('atom.max', 'u32 u64 s32 s64'),
            ('atom.min', 'u32 u64 s32 s64'), ('atom.or', 'b32 b64'), ('atom.xor', 'b32 b64'),
        ]:
            for field in fields.split():
                yield f'{family}.relaxed.{scope}.{field}'
    yield 'red.and.relaxed.cta.b32'


def statement(op, kind):
    load = op.startswith('ld.')
    store = op.startswith(('st.', 'red.'))
    compare = op.startswith('atom.cas.')
    if kind == 'q':
        if store:
            return f'asm volatile("{op} [%0], %1;" :: "l"(where), "q"(value) : "memory")'
        operands = '%0, [%1]' + ('' if load else ', %2, %3' if compare else ', %2')
        added = '' if load else ', "q"(compare), "q"(value)' if compare else ', "q"(value)'
        return f'asm volatile("{op} {operands};" : "=q"(prior) : "l"(where){added} : "memory")'
    if store:
        return f'asm volatile("{op} [%0], %1;" :: "l"(where), "{kind}"(value) : "memory")'
    added = '' if load else (f', "{kind}"(compare)' if compare else '') + f', "{kind}"(value)'
    body = '%0, [%1]' + ('' if load else ', %2, %3' if compare else ', %2')
    return f'asm volatile("{op} {body};" : "={kind}"(prior) : "l"(where){added} : "memory")'


def generate(folder, toolkit=None):
    rows = []
    code = []
    start = 0
    for i, op in enumerate(names()):
        field = op.split('.')[-1]
        width = int(field[1:]) // 8
        wide = width == 16
        scalar = {'f32': 'float', 'f64': 'double'}.get(field, 'U128' if wide else f'uint{8 * width}_t')
        kind = {'f32': 'f', 'f64': 'd'}.get(field, {2: 'h', 4: 'r', 8: 'l', 16: 'q'}[width])
        load = op.startswith('ld.')
        store = op.startswith(('st.', 'red.'))
        cas = op.startswith('atom.cas.')
        read, write, test, at = 'prior', 'value', 'compare', 'where'
        stmt = statement(op, kind)
        if toolkit:
            stmt = toolkit[op]
            if wide:
                scalar = 'Limbs'
            at, write = ('addr', 'val') if op.startswith('red.') else ('__ptr', '__val' if store else '__op')
            read = '__dst'
            test = '__cmp'
            if op.startswith('atom.exch.'):
                read, write = '__old', '__new'
        code.append(f'case {i}: {{')
        if not load:
            code.append(f'  constexpr unsigned width = {width};')
        code.append(f'  using Reg = {scalar};')
        if not store:
            code.append(f'  Reg {read};')
        if not load:
            code.append(f'  const Reg {write} = first<Reg>(source.operand);')
        if cas:
            code.append(f'  const Reg {test} = first<Reg>(source.compare);')
        if toolkit:
            code.append(f'  auto* {at} = where;')
        code.append('  ' + stmt + ';')
        if not store:
            code.append(f'  put(result + {start}, {read});')
        if not load:
            code.append(f'  put(result + {start + (0 if store else width)}, get<Reg>(where));')
        code.append('  return ' + ('0' if load else 'width') + ';')
        code.append('}')
        rows.append(f'{i} {op} {start} {width}')
        start += width * (1 if load or store else 2)
    if len(rows) != 165 or start != 1748 or (toolkit and set(toolkit) != set(names())):
        raise ValueError('bindings changed')
    (folder / 'run.inc').write_text('\n'.join(code) + '\n')
    (folder / 'columns.txt').write_text('\n'.join(rows) + '\n')


def extract(path):
    # Input is the CUDA front end's preprocessed device source. Preserve
    # every clause including its local b128 registers and constraint order.
    result = {}
    wanted = set(names())
    for m in re.finditer(r'asm\s+volatile\s*\((?:R"YYY\(.*?\)YYY"|"[^"]+")\s*:.*?:\s*"memory"\s*\)', path.read_text(), re.S):
        text = m[0]
        if len(text) > 1024 or text.count('asm') != 1:
            continue
        hits = re.findall(r'[\w.]+\.relaxed\.(?:cta|cluster|gpu|sys)\.\w+', text)
        if len(hits) == 1 and hits[0] in wanted:
            if hits[0] in result:
                raise ValueError('duplicated statement ' + hits[0])
            result[hits[0]] = text
    if set(result) != wanted:
        raise ValueError('missing toolkit clauses ' + str(sorted(wanted - set(result))))
    return result


if __name__ == '__main__':
    generate(Path(sys.argv[1]), extract(Path(sys.argv[2])) if len(sys.argv) > 2 else None)
