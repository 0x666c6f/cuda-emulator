# SPDX-License-Identifier: Apache-2.0
"""Writes a PTX module with a kernel for each plain instruction that tools/ptx_module.py lowers by itself: forms.py > forms.ptx

Each kernel is (out, a, b, c, n): thread i reads the 64-bit words a[i], b[i], c[i], and writes the result as a 64-bit word to out[i]."""

W = {'b8': 8, 'u8': 8, 's8': 8, 'b16': 16, 'u16': 16, 's16': 16, 'b32': 32, 'u32': 32, 's32': 32, 'f32': 32, 'b64': 64, 'u64': 64, 's64': 64, 'f64': 64}
INTEGERS = ['u16', 's16', 'u32', 's32', 'u64', 's64']


def kernel(name, body, extra=''):
    return f""".visible .entry {name}(.param .u64 out, .param .u64 a, .param .u64 b, .param .u64 c, .param .u32 n) {{
  .reg .pred %p<8>; .reg .b16 %h<8>; .reg .b32 %r<12>; .reg .b64 %d<16>;{extra}
  mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mad.lo.s32 %r0, %r0, %r1, %r2;
  ld.param.u32 %r1, [n]; setp.ge.u32 %p0, %r0, %r1; @%p0 bra END;
  mul.wide.u32 %d0, %r0, 8;
  ld.param.u64 %d1, [a]; add.s64 %d1, %d1, %d0; ld.global.b64 %d1, [%d1];
  ld.param.u64 %d2, [b]; add.s64 %d2, %d2, %d0; ld.global.b64 %d2, [%d2];
  ld.param.u64 %d3, [c]; add.s64 %d3, %d3, %d0; ld.global.b64 %d3, [%d3];
  mov.b64 %d4, 0;
{body}
  ld.param.u64 %d5, [out]; add.s64 %d5, %d5, %d0; st.global.b64 [%d5], %d4;
END:
  ret;
}}
"""


def typed(op, types, result, more=''):
    """op with sources of the types from a, b and c, and a result of the last type"""
    lines, names = [], []
    kind = {16: '%h', 32: '%r', 64: '%d'}
    for i, t in enumerate(types):
        w = max(W[t], 16)
        r = f'{kind[w]}{5 + i if w != 64 else 8 + i}'
        lines.append(f'  mov.b64 {r}, %d{i + 1};' if w == 64 else f'  cvt.u{w}.u64 {r}, %d{i + 1};')
        names.append(r)
    w = max(W[result], 16)
    out = f'{kind[w]}{1 if w == 16 else 3 if w == 32 else 12}'
    lines.append(f'  {op} {out}, {", ".join(names)}{more};')
    lines.append(f'  mov.b64 %d4, {out};' if w == 64 else f'  cvt.u64.u{w} %d4, {out};')
    return '\n'.join(lines)


def forms():
    for t in INTEGERS:
        for op in ('add', 'sub', 'mul.lo', 'mul.hi', 'div', 'rem', 'min', 'max'):
            yield f'{op}.{t}', typed(f'{op}.{t}', [t, t], t)
        if W[t] < 64:
            wide = f'{t[0]}{2 * W[t]}'
            yield f'mul.wide.{t}', typed(f'mul.wide.{t}', [t, t], wide)
            yield f'mad.wide.{t}', typed(f'mad.wide.{t}', [t, t, wide], wide)
        yield f'mad.lo.{t}', typed(f'mad.lo.{t}', [t, t, t], t)
        yield f'mad.hi.{t}', typed(f'mad.hi.{t}', [t, t, t], t)
        yield f'shr.{t}', typed(f'shr.{t}', [t, 'u32'], t)
        if t[0] == 's':
            for op in ('neg', 'abs'):
                yield f'{op}.{t}', typed(f'{op}.{t}', [t], t)
        for compare in ('eq', 'ne', 'lt', 'le', 'gt', 'ge') + (('lo', 'ls', 'hi', 'hs') if t[0] == 'u' else ()):
            yield f'setp.{compare}.{t}', '\n'.join(typed('X', [t, t], t).split('\n')[:2]) + f'\n  setp.{compare}.{t} %p1, {names(t)}; selp.b64 %d4, 17, 4, %p1;'
    for w in (16, 32, 64):
        for op in ('and', 'or', 'xor'):
            yield f'{op}.b{w}', typed(f'{op}.b{w}', [f'b{w}'] * 2, f'b{w}')
        yield f'not.b{w}', typed(f'not.b{w}', [f'b{w}'], f'b{w}')
        yield f'shl.b{w}', typed(f'shl.b{w}', [f'b{w}', 'u32'], f'b{w}')
        for compare in ('eq', 'ne'):
            yield f'setp.{compare}.b{w}', '\n'.join(typed('X', [f'u{w}'] * 2, f'u{w}').split('\n')[:2]) + f'\n  setp.{compare}.b{w} %p1, {names(f"u{w}")}; selp.b64 %d4, 17, 4, %p1;'
    for t in ('f32', 'f64'):
        two = '\n'.join(typed('X', [t, t], t).split('\n')[:2])
        for compare in ('eq', 'ne', 'lt', 'le', 'gt', 'ge', 'equ', 'neu', 'ltu', 'leu', 'gtu', 'geu', 'num', 'nan'):
            for ftz in (('', '.ftz') if t == 'f32' else ('',)):
                yield f'setp.{compare}{ftz}.{t}', two + f'\n  setp.{compare}{ftz}.{t} %p1, {names(t)}; selp.b64 %d4, 17, 4, %p1;'
        for both in ('and', 'or', 'xor'):
            yield f'setp.lt.{both}.{t}', two + f'\n  setp.gt.u64 %p2, %d3, 9000000000000000000; setp.lt.{both}.{t} %p1|%p3, {names(t)}, %p2;\n  selp.b64 %d4, 17, 4, %p1; selp.b64 %d5, 32, 64, %p3; or.b64 %d4, %d4, %d5;'
        for op in ('neg', 'abs'):
            yield f'{op}.{t}', typed(f'{op}.{t}', [t], t)
        for op, n in (('add', 2), ('sub', 2), ('mul', 2), ('min', 2), ('max', 2), ('fma.rn', 3)):
            text = typed(f'{op}.{t}', [t] * n, t)
            if t == 'f64':  # which of two NaNs comes out is ptxas's choice, so only one at a time
                text = '  setp.nan.f64 %p1, %d1, %d1; setp.nan.f64 %p2, %d2, %d2; setp.nan.f64 %p3, %d3, %d3;\n  and.pred %p4, %p1, %p2; and.pred %p5, %p1, %p3; and.pred %p6, %p2, %p3; or.pred %p4, %p4, %p5; or.pred %p4, %p4, %p6;\n  @%p4 bra SKIP;\n' + text + '\nSKIP:'
            yield f'{op}.{t}', text
        yield f'copysign.{t}', typed(f'copysign.{t}', [t, t], t)
        for op, n in (('div.rn', 2), ('sqrt.rn', 1), ('rcp.rn', 1)):
            for ftz in (('', '.ftz') if t == 'f32' else ('',)):
                text = typed(f'{op}{ftz}.{t}', [t] * n, t)
                if t == 'f64' and n == 2:
                    text = '  setp.nan.f64 %p1, %d1, %d1; setp.nan.f64 %p2, %d2, %d2; and.pred %p4, %p1, %p2; @%p4 bra SKIP;\n' + text + '\nSKIP:'
                yield f'{op}{ftz}.{t}', text
        if t == 'f32':
            for op, n in (('add.ftz', 2), ('sub.ftz', 2), ('mul.ftz', 2), ('fma.rn.ftz', 3), ('mad.rn', 3)):
                yield f'{op}.{t}', typed(f'{op}.{t}', [t] * n, t)
    for to in ('u8', 's8', *INTEGERS):
        for of in ('u8', 's8', *INTEGERS):
            yield f'cvt.{to}.{of}', typed(f'cvt.{to}.{of}', [of], to)
    for t in ('u16', 's16', 'u32', 's32', 'u64', 's64'):
        for f in ('f32', 'f64'):
            yield f'cvt.rn.{f}.{t}', typed(f'cvt.rn.{f}.{t}', [t], f)
            yield f'cvt.rzi.{t}.{f}', typed(f'cvt.rzi.{t}.{f}', [f], t)
    yield 'cvt.sat.f32.f32', typed('cvt.sat.f32.f32', ['f32'], 'f32')
    yield 'cvt.rn.f32.f64', typed('cvt.rn.f32.f64', ['f64'], 'f32')
    yield 'cvt.f64.f32', typed('cvt.f64.f32', ['f32'], 'f64')
    yield 'cvt.rn.f16.f32', typed('cvt.rn.f16.f32', ['f32'], 'b16')
    yield 'cvt.f32.f16', typed('cvt.f32.f16', ['b16'], 'f32')
    for op in ('add', 'sub', 'mul'):
        yield f'{op}.f16x2', typed(f'{op}.f16x2', ['b32', 'b32'], 'b32')
    yield 'fma.rn.f16x2', typed('fma.rn.f16x2', ['b32'] * 3, 'b32')
    for t in ('f16', 'bf16'):
        for op in ('neg', 'abs'):
            yield f'{op}.{t}', typed(f'{op}.{t}', ['b16'], 'b16')
    # 128 bits with the carry from one instruction to the next
    yield 'add.cc', '  add.cc.u64 %d6, %d1, %d2; addc.u64 %d7, %d2, %d3; mul.lo.u64 %d7, %d7, 3; add.s64 %d4, %d6, %d7;'
    yield 'sub.cc', '  sub.cc.u32 %r3, %r0, 7; cvt.u32.u64 %r4, %d1; cvt.u32.u64 %r5, %d2; sub.cc.u32 %r6, %r4, %r5; subc.cc.s32 %r7, %r5, %r4; subc.u32 %r8, 0, 0;\n  mad.wide.u32 %d4, %r6, %r7, 0; cvt.u64.u32 %d5, %r8; xor.b64 %d4, %d4, %d5;'
    yield 'mov.b128', '  .reg .b128 %q; mov.b128 %q, {%d1, %d2}; mov.b128 {%d6, %d7}, %q; sub.s64 %d4, %d6, %d7;'
    yield 'mov.halves', '  mov.b64 {%r4, %r5}, %d1; mov.b32 {%h4, %h5}, %r4; mov.b32 %r6, {%h5, %h4}; mov.b64 %d4, {%r5, %r6};'
    yield 'slct', '  cvt.u32.u64 %r4, %d3; slct.b64.s32 %d4, %d1, %d2, %r4;'
    # Memory: widths, signs, vectors, and the spaces
    for space, declare, base in (('global', '', None), ('shared', ' .shared .align 16 .b8 room[4096];', 'room'), ('local', ' .local .align 16 .b8 room[64];', 'room')):
        lines = ['  ld.param.u64 %d5, [out]; mov.u32 %r3, %nctaid.x; add.s64 %d5, %d5, %d0; mul.wide.u32 %d6, %r1, 8; add.s64 %d5, %d5, %d6;'] if not base else [
            '  and.b32 %r3, %r2, 255; shl.b32 %r3, %r3, 4; mov.u32 %r4, room; add.s32 %r3, %r3, %r4;' if space == 'shared' else '  mov.b64 %d5, room;']
        at = '%r3' if space == 'shared' else '%d5'
        first, second = (0, 8) if base else (0, None)
        lines.append(f'  st.{space}.b64 [{at}], %d1;')
        if base:
            lines.append(f'  st.{space}.v2.b32 [{at}+8], {{%r0, %r2}}; ld.{space}.v4.b32 {{%r5, %r6, %r7, %r8}}, [{at}]; xor.b32 %r5, %r5, %r8; xor.b32 %r6, %r6, %r7;')
        lines.append(f'  ld.{space}.s8 %r9, [{at}+3]; ld.{space}.u8 %h1, [{at}+2]; ld.{space}.s16 %d9, [{at}+6]; ld.{space}.f32 %r10, [{at}+4];')
        lines.append('  cvt.s64.s32 %d4, %r9; cvt.u64.u16 %d8, %h1; mad.lo.s64 %d4, %d4, 1000003, %d8; mad.lo.s64 %d4, %d4, 1000003, %d9; cvt.u64.u32 %d8, %r10; xor.b64 %d4, %d4, %d8;')
        if base:
            lines.append('  mov.b64 %d8, {%r5, %r6}; add.s64 %d4, %d4, %d8;')
        yield f'memory.{space}', '\n'.join(lines), declare
    yield 'generic', """  mov.b64 %d5, spot; cvta.local.u64 %d5, %d5; st.b64 [%d5], %d2; mov.u32 %r4, room; mov.b64 %d6, room; cvta.shared.u64 %d6, %d6; and.b32 %r3, %r2, 255; mul.wide.u32 %d7, %r3, 8; add.s64 %d6, %d6, %d7;
  st.b64 [%d6], %d1; cvta.to.shared.u64 %d7, %d6; cvt.u32.u64 %r5, %d7; ld.shared.b64 %d8, [%r5]; ld.b64 %d9, [%d5]; sub.s64 %d4, %d8, %d9; mov.b64 %d10, shades; and.b32 %r6, %r0, 3; mul.wide.u32 %d11, %r6, 4;
  add.s64 %d10, %d10, %d11; ld.const.u32 %r7, [%d10]; ld.global.u16 %h2, [colours+6]; cvt.u32.u16 %r8, %h2; mad.wide.u32 %d4, %r7, %r8, %d4;""", ' .shared .align 8 .b8 room[2048]; .local .align 8 .b8 spot[8];'
    # Control: loops, tables of branches, predicates, functions
    yield 'loop', """  cvt.u32.u64 %r3, %d1; and.b32 %r3, %r3, 31; mov.b64 %d4, 1;
AGAIN: setp.eq.s32 %p1, %r3, 0; @%p1 bra OUT; mad.lo.s64 %d4, %d4, 6364136223846793005, %d2; add.s32 %r3, %r3, -1; bra.uni AGAIN;
OUT:"""
    yield 'table', """  cvt.u32.u64 %r3, %d2; and.b32 %r3, %r3, 3;
TS: .branchtargets ONE, TWO, THREE, ONE;
  brx.idx %r3, TS;
ONE: add.s64 %d4, %d1, 1; bra DONE;
TWO: shr.u64 %d4, %d1, 3; bra DONE;
THREE: not.b64 %d4, %d1;
DONE:"""
    yield 'guard', '  setp.gt.s64 %p1, %d1, %d2; setp.lt.u64 %p2, %d2, %d3; and.pred %p3, %p1, %p2; not.pred %p4, %p3; or.pred %p5, %p4, %p1; xor.pred %p6, %p5, %p2; mov.pred %p7, %p6;\n  @%p1 add.s64 %d4, %d4, 1; @!%p2 add.s64 %d4, %d4, 2; @%p3 add.s64 %d4, %d4, 4; @%p6 add.s64 %d4, %d4, 8; @%p7 add.s64 %d4, %d4, 16;'
    yield 'call', '  { .param .b64 x0; .param .b64 x1; .param .b64 y; st.param.b64 [x0], %d1; st.param.b64 [x1], %d2; call.uni (y), mixed, (x0, x1); ld.param.b64 %d4, [y]; }'
    yield 'pointer', '  and.b32 %r3, %r0, 1; setp.eq.b32 %p1, %r3, 0; mov.b64 %d6, mixed; mov.b64 %d7, summed; selp.b64 %d6, %d6, %d7, %p1;\n  { .param .b64 x0; .param .b64 x1; .param .b64 y; st.param.b64 [x0], %d1; st.param.b64 [x1], %d3; PROTO: .callprototype (.param .b64 _) _ (.param .b64 _, .param .b64 _); call (y), %d6, (x0, x1), PROTO; ld.param.b64 %d4, [y]; }'


FUSED = {  # a product (%f4, and %f5) and what becomes of it: %f10 and %f11 are the results. ptxas makes one operation of a mul and an add only in some of these
    'add': 'mul.T %f4, %f0, %f1; add.T %f10, %f2, %f4;',
    'subtract': 'mul.T %f4, %f0, %f1; sub.T %f10, %f4, %f2; sub.T %f11, %f3, %f4;',
    'mul.rn': 'mul.rn.T %f4, %f0, %f1; add.T %f10, %f4, %f2;',
    'add.rn': 'mul.T %f4, %f0, %f1; add.rn.T %f10, %f4, %f2;',
    'kept': 'mul.T %f4, %f0, %f1; add.T %f10, %f4, %f2; max.T %f11, %f4, %f3;',
    'two': 'mul.T %f4, %f0, %f1; mul.T %f5, %f2, %f3; add.T %f10, %f4, %f5; sub.T %f11, %f5, %f4;',
    'two.kept': 'mul.T %f4, %f0, %f1; mul.T %f5, %f2, %f3; add.T %f10, %f4, %f5; max.T %f11, %f4, %f3;',
    'chain': 'mul.T %f4, %f0, %f1; mul.T %f5, %f2, %f3; mul.T %f6, %f1, %f2; add.T %f7, %f4, %f5; add.T %f10, %f5, %f6; add.T %f11, %f6, %f7;',
    'itself': 'mul.T %f4, %f0, %f1; add.T %f10, %f4, %f4;',
    'negated': 'mul.T %f4, %f0, %f1; neg.T %f5, %f4; add.T %f10, %f5, %f2; add.T %f11, %f3, %f4;',
    'absolute': 'mul.T %f4, %f0, %f1; abs.T %f5, %f4; add.T %f10, %f5, %f2;',
    'changed': 'mul.T %f4, %f0, %f1; mov.BITS %f0, %f3; add.T %f10, %f4, %f0; mov.BITS %f4, %f2; mov.BITS %f11, %f4;',
    'branch': 'mul.T %f4, %f0, %f1; mov.BITS %f10, %f0; @%p1 bra OVER; add.T %f10, %f4, %f2;\nOVER:',
    'guarded': 'mul.T %f4, %f0, %f1; mov.BITS %f10, %f0; @%p1 add.T %f10, %f4, %f2;',
    'guarded.mul': 'mov.BITS %f4, %f3; @%p1 mul.T %f4, %f0, %f1; add.T %f10, %f4, %f2;',
    'division': 'mul.T %f4, %f0, %f1; div.rn.f32 %r9, %r7, %r8; setp.gt.f32 %p2, %r9, %r8; selp.BITS %f5, %f2, %f3, %p2; add.T %f10, %f4, %f5;',
    'store': 'mul.T %f4, %f0, %f1; ld.param.u64 %d5, [out]; add.s64 %d5, %d5, %d0; @%p1 st.global.b64 [%d5], %d4; add.T %f10, %f4, %f2;',
    'ftz': 'mul.ftz.f32 %f4, %f0, %f1; add.ftz.f32 %f10, %f4, %f2; mul.f32 %f5, %f1, %f2; add.ftz.f32 %f11, %f5, %f0;',
    'sat': 'mul.f32 %f4, %f0, %f1; add.sat.f32 %f10, %f4, %f2; mul.sat.f32 %f5, %f1, %f2; add.f32 %f11, %f5, %f0;',
}


def fused():
    kinds = {'f32': ('b32', 0x83FFFFFF, 0x3C000000), 'f64': ('b64', 0x803FFFFFFFFFFFFF, 0x3FC0000000000000), 'f16': ('b16', 0x8FFF, 0x3000), 'bf16': ('b16', 0x83FF, 0x3C00), 'f16x2': ('b32', 0x8FFF8FFF, 0x30003000)}

    def numbers(t, body):
        """Four numbers near 1, as only then the two roundings show. Each eighth thread takes the word as it is"""
        bits, keep, there = kinds[t]
        w = bits[1:]
        text = f'  .reg .{bits} %f<40>; and.b32 %r7, %r0, 7; setp.eq.s32 %p7, %r7, 0; setp.gt.s64 %p1, %d1, %d2; cvt.u32.u64 %r7, %d1; cvt.u32.u64 %r8, %d2;\n  '
        text += 'shr.u64 %d8, %d1, 13; xor.b64 %d8, %d8, %d3;\n'
        for i, d in enumerate(('%d1', '%d2', '%d3', '%d8')):
            text += f'  and.b64 %d9, {d}, {keep}; or.b64 %d9, %d9, {there};' + (f' selp.b64 %d9, {d}, %d9, %p7;' if t != 'f64' else '') + (f' mov.b64 %f{i}, %d9;' if w == '64' else f' cvt.u{w}.u64 %f{i}, %d9;') + '\n'
        for i in (10, 11):
            text += f'  mov.{bits} %f{i}, 0;'
        text += '\n  ' + body.replace('.T ', f'.{t} ').replace('BITS', bits) + '\n'
        for i in (10, 11):
            text += f'  mov.b64 %d9, %f{i};' if w == '64' else f'  cvt.u64.u{w} %d9, %f{i};'
            text += ' mad.lo.s64 %d4, %d4, 1000003, %d9;\n'
        return text
    for name, body in FUSED.items():
        for t in ('f32',) if name in ('ftz', 'sat') else ('f32', 'f64') if name == 'absolute' else kinds:
            if t == 'f16x2' and ('sub.' in body or 'max.' in body or 'neg.' in body):
                continue
            yield f'fused.{name}.{t}', numbers(t, body)
    # And some that nobody chose
    import random
    dice = random.Random(13)
    for n in range(60):
        t, lines, there = dice.choice(('f32', 'f32', 'f64', 'f16')), [], [0, 1, 2, 3]
        for i in range(12, 26):
            op, a, b = dice.choice(('mul', 'mul', 'mul', 'add', 'add', 'add', 'sub', 'sub', 'neg', 'mov', 'mul.rn', 'add.rn')), dice.choice(there[-5:]), dice.choice(there[-7:])
            guard = '@%p1 ' if op in ('add', 'mov') and dice.random() < .15 else ''
            if guard:
                lines.append(f'mov.BITS %f{i}, %f{b};')
            lines.append(f'{guard}{op}.{"BITS" if op == "mov" else "T"} %f{i}, %f{a}' + ('' if op in ('neg', 'mov') else f', %f{b}') + ';')
            there.append(i)
        lines.append('mov.BITS %f10, %f25; mov.BITS %f11, %f24;')
        yield f'fused.{n}.{t}', numbers(t, ' '.join(lines))


def names(t):
    w = max(W[t], 16)
    kind = {16: '%h', 32: '%r', 64: '%d'}[w]
    return f'{kind}{5 if w != 64 else 8}, {kind}{6 if w != 64 else 9}'


HEAD = """.version 9.5
.target sm_121a
.address_size 64
.const .align 4 .u32 shades[4] = {7, 0xFFFFFFFF, 12, 1000003};
.global .align 2 .u16 colours[4] = {1, 2, 3, 40000};
.func (.param .b64 y) mixed(.param .b64 x0, .param .b64 x1);
.func (.param .b64 y) summed(.param .b64 x0, .param .b64 x1) {
  .reg .b64 %d<4>;
  ld.param.b64 %d1, [x0]; ld.param.b64 %d2, [x1]; add.s64 %d3, %d1, %d2; st.param.b64 [y], %d3; ret;
}
.func (.param .b64 y) mixed(.param .b64 x0, .param .b64 x1) {
  .reg .b64 %d<8>; .reg .pred %p;
  ld.param.b64 %d1, [x0]; ld.param.b64 %d2, [x1]; mul.lo.s64 %d3, %d1, %d2; setp.gt.s64 %p, %d3, 0; @%p bra SMALL;
  { .param .b64 z0; .param .b64 z1; .param .b64 z; st.param.b64 [z0], %d3; st.param.b64 [z1], %d2; call.uni (z), summed, (z0, z1); ld.param.b64 %d3, [z]; }
SMALL: xor.b64 %d3, %d3, 0x5555; st.param.b64 [y], %d3; ret;
}
"""


def listing():
    return [(f'k{i}', name, body, *extra) for i, (name, body, *extra) in enumerate([*forms(), *fused()])]


def module():
    return HEAD + '\n'.join(kernel(k, body, *extra) for k, _, body, *extra in listing()) + '\n'


if __name__ == '__main__':
    print(module(), end='')
