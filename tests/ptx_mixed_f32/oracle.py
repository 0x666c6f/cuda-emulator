# SPDX-License-Identifier: Apache-2.0
"""Exact-integer oracle for the 56 mixed forms, independent of the emulator: every finite operand is m * 2^e with integers,
the sum or the fused product and sum is exact, and one rounding to FP32 follows. The rule it checks (docs/PTX_MIXED_F32.md):
NaN results are 0x7fffffff, .sat maps NaN and everything not above +0 to +0 and everything from 1 up to 1.0, no flush of subnormals.
oracle.py ROWS.bin STEP: checks every STEP-th row of a dump of mixed.cu against the oracle."""
import array
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import FORMS  # noqa: E402

C = (0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0xbf400000, 0x3fc00001, 0xb3800000, 0x00000001,
     0x80800000, 0x477fe000, 0xff7fffff, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc12345, 0xff812345)
B = (0x3c00, 0xbc00, 0x3c01, 0x0001, 0x7bff, 0x8000, 0x0000, 0x4200, 0x3555, 0x7c00, 0x7f80, 0xfe01, 0x0400, 0x0080, 0xc800, 0x5bff)
M64 = (1 << 64) - 1
NAN = 0x7fffffff


def mix(x):
    x = (x + 0x9e3779b97f4a7c15) & M64
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & M64
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & M64
    return x ^ (x >> 31)


def operands(i):
    k = i >> 16
    if k < 16:
        return i & 0xffff, B[k], C[k]
    h = mix(i)
    return h & 0xffff, (h >> 16) & 0xffff, h >> 32


def decode(word, ebits, mbits):
    """('nan',) or ('inf', sign) or ('num', sign, m, e) with value (-1)^sign * m * 2^e"""
    sign = word >> (ebits + mbits)
    e = (word >> mbits) & ((1 << ebits) - 1)
    m = word & ((1 << mbits) - 1)
    bias = (1 << (ebits - 1)) - 1
    if e == (1 << ebits) - 1:
        return ('nan',) if m else ('inf', sign)
    if e == 0:
        return ('num', sign, m, 1 - bias - mbits)
    return ('num', sign, m | 1 << mbits, e - bias - mbits)


def f32_round(sign, m, e, mode):
    """Round (-1)^sign * m * 2^e (m > 0) to FP32 bits"""
    # value = m * 2^e; target: q * 2^E with q < 2^24, E >= -149
    n = m.bit_length()
    E = max(e + n - 24, -149)
    if E > e:
        shift = E - e
        q, rest = m >> shift, m & ((1 << shift) - 1)
        half = 1 << (shift - 1)
    else:
        q, rest, half = m << (e - E), 0, 1
    if rest:
        up = {'rn': rest > half or (rest == half and q & 1), 'rz': False, 'rm': sign == 1, 'rp': sign == 0}[mode]
        q += up
    if q == 1 << 24:
        q, E = 1 << 23, E + 1
    if q == 0:
        return sign << 31
    if q >= 1 << 23:
        exp = E + 150
        if exp >= 255:
            to_inf = {'rn': True, 'rz': False, 'rm': sign == 1, 'rp': sign == 0}[mode]
            return sign << 31 | (0x7f800000 if to_inf else 0x7f7fffff)
        return sign << 31 | exp << 23 | (q - (1 << 23))
    return sign << 31 | q  # subnormal


def exact(form, a, b, c):
    op, half = form.split('.')[0], form.split('.')[-1]
    mode = next((w for w in form.split('.') if w in ('rn', 'rz', 'rm', 'rp')), 'rn')
    hb = (8, 7) if half == 'bf16' else (5, 10)
    x = decode(a, *hb)
    z = decode(c, 8, 23)
    if op == 'sub' and z[0] != 'nan':
        z = (z[0], 1 - z[1], *z[2:])
    terms = []
    if op == 'fma':
        y = decode(b, *hb)
        if 'nan' in (x[0], y[0], z[0]):
            return NAN
        if (x[0] == 'inf' and y[0] == 'num' and y[2] == 0) or (y[0] == 'inf' and x[0] == 'num' and x[2] == 0):
            return NAN
        if x[0] == 'inf' or y[0] == 'inf':
            terms.append(('inf', x[1] ^ y[1]))
        else:
            terms.append(('num', x[1] ^ y[1], x[2] * y[2], x[3] + y[3]))
    else:
        if 'nan' in (x[0], z[0]):
            return NAN
        terms.append(x)
    terms.append(z)
    infs = {t[1] for t in terms if t[0] == 'inf'}
    if len(infs) == 2:
        return NAN
    if infs:
        return infs.pop() << 31 | 0x7f800000
    (_, s1, m1, e1), (_, s2, m2, e2) = terms
    e = min(e1, e2)
    v = (-1) ** s1 * (m1 << (e1 - e)) + (-1) ** s2 * (m2 << (e2 - e))
    if v == 0:
        if m1 == 0 and m2 == 0 and s1 == s2:
            return s1 << 31
        return (1 << 31) if mode == 'rm' else 0
    return f32_round(int(v < 0), abs(v), e, mode)


def saturate(word):
    if (word & 0x7fffffff) > 0x7f800000 or word >> 31 or word == 0:
        return 0
    return min(word, 0x3f800000)


def expected(form, a, b, c):
    word = exact(form, a, b, c)
    return saturate(word) if '.sat' in form else word


def main():
    words = array.array('I')
    words.frombytes(Path(sys.argv[1]).read_bytes())
    step = int(sys.argv[2])
    n = len(FORMS)
    rows = len(words) // n
    bad = checked = 0
    for i in range(0, rows, step):
        a, b, c = operands(i)
        for f, form in enumerate(FORMS):
            want, got = expected(form, a, b, c), words[i * n + f]
            checked += 1
            if want != got:
                bad += 1
                if bad <= 10:
                    print(f'row {i} {form} a={a:04x} b={b:04x} c={c:08x}: oracle {want:08x}, run {got:08x}')
    print(f'{checked:,} words checked against the exact oracle, {bad} differ')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
