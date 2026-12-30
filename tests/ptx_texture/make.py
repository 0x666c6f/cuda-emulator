"""Writes reads.inc: each read of a texture object as inline PTX, in eight ways. make.py > reads.inc"""
GEOMETRY = {'1D': '1d', '2D': '2d', '3D': '3d', '1DL': 'a1d', '2DL': 'a2d', 'CUBE': 'cube', 'CUBEL': 'acube'}
OPS = {**{('' if 'CUBE' in k else 'T') + k: ('', g) for k, g in GEOMETRY.items()}, **{'L' + k: ('.level', g) for k, g in GEOMETRY.items()}, **{'G' + k: ('.grad', g) for k, g in GEOMETRY.items()}}
# What each way asks for: the type, whether it takes the predicate, a value to compare with, and FP32 in registers of whole numbers
WAYS = [('v4.f32', True, False, False), ('v4.u32', False, False, False), ('v4.s32', True, False, False), ('v4.f16', False, False, False), ('v2.f16x2', True, False, False), ('v4.f32', False, True, False), ('v4.f32', False, False, True)]


def statement(name, inputs, before, after, way, compare=True):
    """The asm statement: `before` is the name up to the type, `after` what follows the texture and coordinates."""
    dtype, resident, depth, bare = way
    count = 2 if dtype == 'v2.f16x2' else 4
    kind = 'h' if dtype == 'v4.f16' else 'f' if dtype == 'v4.f32' and not bare else 'r'
    outs = [f'"={kind}"({kind}[{i}])' for i in range(count)] + ['"=r"(p)'] * resident
    ins, place = [], lambda c, v: (ins.append(f'"{c}"({v})'), f'%{len(outs) + len(ins) - 1}')[1]
    texture = place('l', 't')
    text = f'{before}.{dtype}.{name} {{{", ".join(f"%{i}" for i in range(count))}}}{"|q" * resident}, [{texture}, {inputs(place)}]{after(place)}'
    text += ', ' + place('f', '0.5f') if depth and compare else ''
    text = f'{{ .reg .pred q; {text}; selp.b32 %{count}, 1, 0, q; }}' if resident else text + ';'
    return f'asm volatile("{text}" : {", ".join(outs)} : {", ".join(ins)});'


def four(items, always=False):
    return '{' + ', '.join(items + items[-1:] * (len(items) == 3)) + '}'


def case(op, bodies):
    return f'    case {op}:\n' + ''.join(f'      if constexpr (WAY == {i}) {b}\n' for i, b in enumerate(bodies) if b) + '      break;\n'


def source():
    text = '// Written by make.py: do not change.\ntemplate <int WAY>\n__device__ void read(int op, unsigned long long t, const Query& q, unsigned* out) {\n  float f[4] = {};\n  unsigned r[4] = {}, p = 1;\n  unsigned short h[4] = {};\n  switch (op) {\n'
    for op, (detail, g) in OPS.items():
        dims = {'1d': 1, '2d': 2, 'a1d': 1, 'a2d': 2}.get(g, 3)
        coordinates = lambda place: four(([place('r', 'q.layer')] if g[0] == 'a' else []) + [place('f', 'q.' + v) for v in 'xyz'[:dims]])
        after = {'': lambda place: '', '.level': lambda place: ', ' + place('f', 'q.level'), '.grad': lambda place: ''.join(', ' + four([place('f', f'q.{d}[{i}]') for i in range(dims)]) for d in ('dx', 'dy'))}[detail]
        bodies = [statement('f32', coordinates, f'tex{detail or (".base" if i % 2 else "")}.{g}', after, w) if not (w[2] and (detail == '.grad' or g == '3d')) else '' for i, w in enumerate(WAYS)]
        text += case(op, bodies)
    text += case('FETCH1D', [statement('s32', lambda place: '{' + place('r', 'q.layer') + '}', 'tex.1d', lambda place: '', w) if not w[2] else '' for w in WAYS])
    text += '    case GATHER:\n'
    for c, name in enumerate('rgba'):
        text += f'      if ((q.layer & 3) == {c}) {{\n' + ''.join('        if constexpr (WAY == %d) %s\n' % (i, statement('f32', lambda place: '{' + place('f', 'q.x') + ', ' + place('f', 'q.y') + '}', f'tld4.{name}.2d', lambda place: '', w)) for i, w in enumerate(WAYS) if 'f16' not in w[0]) + '      }\n'
    text += '      break;\n    default: break;\n  }\n  for (int i = 0; i < 4; ++i) out[i] = WAY == 3 ? h[i] : WAY == 0 || WAY == 5 ? __float_as_uint(f[i]) : r[i];\n  if (!p) out[0] ^= 0x5A5A5A5Au;\n}\n'
    return text


if __name__ == '__main__':
    print(source(), end='')
