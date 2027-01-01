# SPDX-License-Identifier: Apache-2.0
"""Expand a finite PTX inventory into CUDA calls. No dependency on the translator."""
from pathlib import Path
import sys


def functions():
    for op in ('min', 'max'):
        for ty in ('s32', 'u32', 's16x2', 'u16x2'):
            for tag in ('which', 'three', 'plus', 'pair'):
                for rectify in (False, True):
                    if rectify and (tag == 'which' or ty[0] == 'u'):
                        continue
                    if tag == 'pair' and not rectify:
                        continue
                    base = dict(which='b' + op, three=op + '3', plus='add' + op, pair=op)[tag]
                    name = f'__vi{base}_{ty}' + ('_relu' if rectify else '')
                    yield name, tag, ty, op, rectify


def inline(tag, ty, op, rectify):
    is_pair = ty.endswith('x2')
    operation = f'{op}.{ty}' + ('.relu' if rectify else '')
    if tag == 'which':
        if is_pair:
            # Read back the source index in each part. Ties take the first one.
            ext = '.s16' if ty.startswith('s') else '.u16'
            return ('{ .reg .pred p,q; .reg ' + ext + ' lo,hi,x,y; '
                    + operation + ' %0,%3,%4; mov.b32 {lo,hi},%0; mov.b32 {x,y},%3; '
                    + f'setp.eq{ext} p,lo,x; setp.eq{ext} q,hi,y; '
                    + 'selp.b32 %1,1,0,q; selp.b32 %2,1,0,p; }')
        cmp = 'ge' if op == 'max' else 'le'
        return ('{ .reg .pred __$hit; '
                + f'setp.{cmp}.{ty} __$hit,%2,%3; selp.{ty} %0,%2,%3,__$hit; '
                + f'selp.{ty} %1,1,0,__$hit; }}')
    if tag == 'pair':
        return operation + ' %0,%1,%2;'
    first = 'add.' + ty if tag == 'plus' else operation
    temporary = 'b32' if is_pair else ty
    return f'{{ .reg .{temporary} t; {first} t,%1,%2; {operation} %0,t,%3; }}'


def choices():
    lines, pos = [], 0
    for name, tag, ty, op, rectify in functions():
        args = ['a', 'b'] + (['c'] if tag in ('three', 'plus') else [])
        flags = (['high', 'low'] if ty.endswith('x2') else ['first']) if tag == 'which' else []
        out = ['chosen'] + flags
        call = [('int(' + x + ')') if ty == 's32' else x for x in args] + ['&' + p for p in flags]
        lines += ['{', '#ifdef PICK_NATIVE']
        if flags:
            lines.append('  bool ' + ', '.join(flags) + ';')
        lines += [f'  U chosen = U({name}({", ".join(call)}));', '#else',
                  '  U ' + ', '.join(out) + ';',
                  '  asm volatile("' + inline(tag, ty, op, rectify) + '"',
                  '       : ' + ', '.join(f'"=r"({x})' for x in out),
                  '       : ' + ', '.join(f'"r"({x})' for x in args) + ');', '#endif']
        for field in out:
            lines.append(f'  z[{pos}] = {field};')
            pos += 1
        lines.append('}')
    return lines, pos


def lane_ops():
    for ty, arg, kind, typename in [
            ('16', 'uv', 'h', 'H'), ('32', 'ab', 'r', 'U'), ('64', 'xy', 'l', 'L'),
            ('16x2', 'ab', 'r', 'U'), ('8x4', 'ab', 'r', 'U')]:
        for sign in 'su':
            for op in ('min', 'max', 'add'):
                yield f'{op}.{sign}{ty}', arg, kind, typename
                if sign == 's' and ty in ('32', '16x2', '8x4') and op != 'add':
                    yield f'{op}.relu.s{ty}', arg, kind, typename
                    yield f'{op}.s{ty}.relu', arg, kind, typename


def lanes():
    lines = []
    for i, (op, args, k, ty) in enumerate(lane_ops()):
        lines.append(f'{{ {ty} d; asm volatile("{op} %0,%1,%2;" : "={k}"(d) : '
                     f'"{k}"({args[0]}), "{k}"({args[1]})); z[{i}] = d; }}')
    return lines, len(lines)


def comparisons():
    for width, k, a, b in [('16', 'h', 'u', 'v'), ('32', 'r', 'a', 'b'), ('64', 'l', 'x', 'y')]:
        for sign, seq in [('b', 'eq ne'), ('s', 'eq ne lt le gt ge'), ('u', 'eq ne lt le gt ge lo ls hi hs')]:
            for rel in seq.split():
                for comb in ('', '.and', '.or', '.xor'):
                    yield rel + comb, sign + width, k, a, b, bool(comb)


def predicates():
    lines = []
    for i, (attr, ty, k, a, b, combine) in enumerate(comparisons()):
        # The predicate is also a destination. Both new values must depend on its old value.
        extra = (',!p' if i % 3 == 0 else ',p') if combine else ''
        statements = ['.reg .pred p, q']
        if combine:
            statements.append('setp.ne.u32 p,%7,0')
        for d, dtype in enumerate(('s32', 'u32', 'f32')):
            statements.append(f'set.{attr}.{dtype}.{ty} %{d},%5,%6{extra}')
        statements += [f'setp.{attr}.{ty} p|q,%5,%6{extra}', 'selp.b32 %3,1,0,p', 'selp.b32 %4,1,0,q']
        srcs = f'"{k}"({a}), "{k}"({b})' + (', "r"(control)' if combine else '')
        lines += ['{ U s, t, p, q; float f;',
                  '  asm volatile("{ ' + '; '.join(statements) + '; }"',
                  '       : "=r"(s), "=r"(t), "=f"(f), "=r"(p), "=r"(q)',
                  f'       : {srcs});', f'  z[{i}] = encode(s, t, raw<U>(f), p, q); }}']
    return lines, i + 1


def generate(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, make in [('choices', choices), ('lanes', lanes), ('predicates', predicates)]:
        code, count = make()
        (folder / (name + '.inc')).write_text('\n'.join(code) + '\n')
        (folder / (name + '.h')).write_text(f'constexpr unsigned {name}_count = {count};\n')


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
