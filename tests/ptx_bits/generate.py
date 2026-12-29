# SPDX-License-Identifier: Apache-2.0
"""Generate the operand inventory independently of the translator."""
from pathlib import Path
import sys


def cases():
    for ty, a in [('32', 'a'), ('64', 'x')]:
        for op in ('clz', 'popc', 'brev'):
            yield f'{op}.b{ty}', a if op == 'brev' else 'a', a
        for sign in 'su':
            for how in ('', '.shiftamt'):
                yield f'bfind{how}.{sign}{ty}', 'a', a
            yield f'bfe.{sign}{ty}', a, a + 'rs'
        yield f'bfi.b{ty}', a, ('ab' if a == 'a' else 'xy') + 'rs'
    yield 'fns.b32', 'a', 'aje'
    for mode in ('wrap', 'clamp'):
        yield f'bmsk.{mode}.b32', 'a', 'pn'
        for sg in 'su':
            yield f'szext.{mode}.{sg}32', 'a', 'an'
        for side in 'lr':
            yield f'shf.{side}.{mode}.b32', 'a', 'abn'
    for mode in ('', '.f4e', '.b4e', '.rc8', '.rc16', '.ecl', '.ecr'):
        yield 'prmt.b32' + mode, 'a', 'abc'
    for ty, a, b in [('16', 'u', 'v'), ('32', 'a', 'b'), ('64', 'x', 'y')]:
        for name in ('and', 'or', 'xor'):
            yield f'{name}.b{ty}', a, a + b
        for name in ('not', 'cnot'):
            yield f'{name}.b{ty}', a, a
        yield f'shl.b{ty}', a, a + 'n'
        for family in 'bsu':
            yield f'shr.{family}{ty}', a, a + 'n'
    for name in ('dp4a', 'dp2a.lo', 'dp2a.hi'):
        for signed_a in 'su':
            for signed_b in 'su':
                yield f'{name}.{signed_a}32.{signed_b}32', 'a', 'abc'


def generate(folder):
    folder.mkdir(exist_ok=True, parents=True)
    ops = list(cases())
    assert len(ops) == len(set(k for k, _, _ in ops))
    kinds = {v: 'r' for v in 'abcpnjers'}
    kinds.update(u='h', v='h', x='l', y='l')
    types = {'h': 'H', 'r': 'U', 'l': 'L'}
    lines = []
    for i, (op, out, args) in enumerate(ops):
        kind = kinds[out]
        inputs = ', '.join(f'"{kinds[arg]}"({arg})' for arg in args)
        text = ', '.join(f'%{k}' for k in range(len(args) + 1))
        lines.append(f'{{ {types[kind]} d; asm volatile("{op} {text};" : "={kind}"(d) : {inputs}); z[{i}] = d; }}')
    (folder / 'count.h').write_text(f'constexpr unsigned cases = {len(ops)};\n')
    (folder / 'ops.inc').write_text('\n'.join(lines) + '\n')
    (folder / 'names.inc').write_text(''.join(f'"{op}",\n' for op, _, _ in ops))
    (folder / 'tables.inc').write_text(''.join(f'table<{i}>(arg, line + {i} * combinations);\n' for i in range(256)))


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
