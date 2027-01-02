"""Exact rules for tests/ptx_video_simd_mixed, written from PTX ISA 9.5 Section 9.7.17.7 (SIMD video instructions)."""
import array
import generate


def lanes(v, width, signed):
    out = []
    for i in range(32 // width):
        x = (v >> (i * width)) & ((1 << width) - 1)
        out.append(x - (1 << width) if signed and x >> (width - 1) else x)
    return out


def lane(op, x, y, rule=None):
    s = x + y
    if op == 'vadd':
        return s
    if op == 'vsub':
        return x - y
    if op == 'vavrg':
        if rule == 'avrg-half-up':
            return (s + 1) >> 1
        return (s + 1) >> 1 if s >= 0 else -((1 - s) >> 1)
    if op == 'vabsdiff':
        return abs(x - y)
    return min(x, y) if op == 'vmin' else max(x, y)


def value(op, a, b, c, rule=None):
    """PTX ISA rule: each 16-bit (2) or 8-bit (4) lane of a and b is read by the type of its operand and combined exactly
    (vavrg halves the exact sum with a tie rounded away from zero); .sat clamps the lane result to the range of the
    destination type in that lane width; otherwise its low bits are kept; every lane of d is written (default mask).
    A rule name gives a deliberately wrong variant."""
    p = op.split('.')
    name, width = p[0][:-1], 16 if p[0][-1] == '2' else 8
    x = lanes(a, width, p[2] == 's32' if rule != 'a-unsigned' else False)
    y = lanes(b, width, p[3] == 's32' if rule != 'b-unsigned' else False)
    sat = p[-1] == 'sat'
    dsigned = (p[1] == 's32') != (rule == 'sat-other-sign')
    m = (1 << width) - 1
    d = 0
    for i, (u, v) in enumerate(zip(x, y)):
        t = lane(name, u, v, rule)
        if sat and rule != 'no-sat':
            lo, hi = (-(1 << (width - 1)), (1 << (width - 1)) - 1) if dsigned else (0, m)
            t = min(max(t, lo), hi)
        d |= (t & m) << (i * width)
    return d


def expected(inputs, rule=None, fs=None):
    fs = list(generate.forms()) if fs is None else fs
    return array.array('I', (value(op, *inputs[3 * i:3 * i + 3], rule) for i in range(len(inputs) // 3) for op in fs))
