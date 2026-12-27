"""Finite K14 weight and equal-logit draw oracles. No host transcendental functions."""
from fractions import Fraction as Q
import math
import random
import struct


def bits(x, size=64):
    fmt = '>d' if size == 64 else '>f'
    return int.from_bytes(struct.pack(fmt, x), 'big')


def value(word, size=64):
    fmt = '>d' if size == 64 else '>f'
    return Q(struct.unpack(fmt, word.to_bytes(size // 8, 'big'))[0])


def rn(x, precision=53):
    """Round an exact fraction at the spacing of its binade, including gradual underflow."""
    if not x:
        return Q(0)
    x = Q(x)
    top = abs(x.numerator).bit_length() - x.denominator.bit_length()
    if abs(x) < Q(2)**top:
        top -= 1
    step = Q(2)**max(top + 1 - precision, -1074 if precision == 53 else -149)
    return round(x / step) * step  # Fraction.__round__ breaks exact ties to even


# sparkplug-core/src/numerics.rs, exp64. Fixed operations, not correctly rounded real exp.
INV, HI, LO = map(value, (0x3ff71547652b82fe, 0x3fe62e42fee00000, 0x3dea39ef35793c76))
COEFF = [rn(Q(1, math.factorial(i))) for i in range(14)]
PINNED = [(-1., 0x3fd78b56362cef38), (-5.298317366548036, 0x3f747ae147ae147d),
          (-0.3465735902799727, 0x3fe6a09e667f3bcc), (-37.25, 0x3c93278bcd70e981),
          (-744.5, 1), (88.7228394, 0x47f000004d65aeee)]


def exp_bits(x, low=LO):
    if x < Q(-745.1332191019412):
        return 0
    if x > Q(709.782712893384):
        return 0x7ff0000000000000
    k = math.floor(rn(rn(x * INV) + Q(1, 2)))
    r = rn(rn(x - rn(k * HI)) - rn(k * low))
    p = COEFF[-1]
    for c in reversed(COEFF[:-1]):
        p = rn(rn(p * r) + c)
    # First scaling is exact and normal for the admitted exponents.
    y = rn(p * Q(2)**k)
    return bits(y) if y < 2**1024 else 0x7ff0000000000000


def weights():
    rng = random.Random(0x140079)
    rows = [(1., 0., [0., -0., -1., -37.25, -708., -709., -744.5, -745., -746.,
                      -2**-149, -2**-126, -8., -0.34657359])]
    for t, best in [(0.7, 1.25), (0.25, -2.), (0.99, 64.)]:
        rows.append((t, best, [best] + [best - rng.random() * 12 for _ in range(64)]))
    tape, answers, reversed_order = [], [], []
    for temp, best, logits in rows:
        words = [bits(f, 32) for f in [temp, best, *logits]]
        tape.append(str(len(logits)) + ' ' + ' '.join(f'{w:x}' for w in words))
        t, m, *ls = [value(w, 32) for w in words]
        for x in ls:
            answers.append(exp_bits(rn(rn(x / t, 24) - rn(m / t, 24), 24)))
            reversed_order.append(exp_bits(rn(rn(x - m, 24) / t, 24)))
    return tape, answers, reversed_order


def philox(seed, position, stream):
    base = 1 << 32
    a, b, c, d = position % base, position // base, stream, 0
    for i in range(10):
        hi, lo = divmod(0xd2511f53 * a, base)
        hj, lj = divmod(0xcd9e8d57 * c, base)
        a, b = hj ^ b ^ ((seed + i * 0x9e3779b9) % base), lj
        c, d = hi ^ d ^ ((seed // base + i * 0xbb67ae85) % base), lo
    return a, b, c, d


def draw(kind, seed, pos, residual_stream=2):
    def u(offset, stream=0):
        a, b, _, _ = philox(seed, pos + offset, stream)
        return Q((a << 32 | b) >> 11, 2**53) if stream else Q(a >> 8, 2**24)

    if kind == 0:  # exactly 2048 uniform logits, clear the old overflow
        return math.floor(u(1) * 2048), 31, 0
    if kind == 1:  # 2049, greedy and overflow
        return 0, 31, 1
    if kind == 2:  # min_p below contract, greedy plus numeric fault
        return 2, 2, 5
    # Screened rows retain overflow. A zero-total draft falls back to the same plain draw.
    ids = [2, 5, 9]
    token = ids[math.floor(u(1) * 3)]
    if kind == 5:  # one-hot draft q, uniform p. Rejecting leaves exactly half on each other ID.
        token = 2 if u(1, 1) < rn(Q(1, 3)) else ids[1 + int(u(1, residual_stream) >= Q(1, 2))]
    return token, ids[math.floor(u(2) * 3)], 1


def draws():
    rng = random.Random(0x140079)
    pairs = [(3, 2)] + [(rng.getrandbits(64), rng.getrandbits(56)) for _ in range(10)]
    return [(kind, *pairs[0]) for kind in range(3)] + [(kind, *p) for p in pairs for kind in (3, 4, 5)]
