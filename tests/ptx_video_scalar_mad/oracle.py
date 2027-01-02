"""Exact rules for tests/ptx_video_scalar_mad, written from PTX ISA 9.5 Section 9.7.17.5 (vmad)."""
import array
import generate


def word(v, signed):
    return v - (1 << 32) if signed and v >> 31 else v


def value(op, a, b, c, rule=None):
    """PTX ISA rule: a and b are read by their types and multiplied exactly; c is signed if a or b is signed, and is
    added exactly; .shr7 and .shr15 shift that sum right arithmetically; .sat then clamps to the destination type;
    otherwise the low 32 bits are kept. A rule name gives a deliberately wrong variant."""
    p = op.split('.')
    d, ta, tb = p[1], p[2], p[3]
    x, y = word(a, ta == 's32'), word(b, tb == 's32')
    csigned = {'c-unsigned': False, 'c-by-d': d == 's32'}.get(rule, ta == 's32' or tb == 's32')
    t = x * y + word(c, csigned)
    k = 7 if 'shr7' in p else 15 if 'shr15' in p else 0
    sat = 'sat' in p

    def clamp(v):
        lo, hi = (-(1 << 31), (1 << 31) - 1) if d == 's32' else (0, (1 << 32) - 1)
        return min(max(v, lo), hi)
    if sat and rule == 'sat-before-shift':
        t = clamp(t) >> k
    else:
        t = int(t / (1 << k)) if rule == 'shift-toward-zero' and k else t >> k
        if sat:
            t = clamp(t)
    return t & 0xffffffff


def expected(inputs, rule=None, fs=None):
    fs = list(generate.forms()) if fs is None else fs
    return array.array('I', (value(op, *inputs[3 * i:3 * i + 3], rule) for i in range(len(inputs) // 3) for op in fs))
