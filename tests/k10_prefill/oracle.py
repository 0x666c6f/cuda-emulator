# SPDX-License-Identifier: Apache-2.0
"""One head of the gated delta-product mixer over a window of tokens, in scalar Python from its equations.

It shares no code with the kernels or with tests/k09_gdp, and knows nothing of threads, blocks, shared memory or the
order of a sum. Two kinds of arithmetic:

Exact    has one answer or none. A product or sum must be an FP32 number, a sum must be the same in every order, and a
         curve is known only where FP32 leaves no choice: exp(0) = 1, or so far out that an error of an ulp in exp or
         log1p is lost. What it returns does not depend on a math library.
Double   is FP64, for ordinary numbers, within a bound."""

from fractions import Fraction
import math
import struct


class Inexact(Exception):
    """These inputs have no single FP32 answer."""


def fp32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16_bits(x):
    """x to the nearest BF16, a tie to even."""
    if x == 0:
        return 0x8000 if math.copysign(1, x) < 0 else 0
    m, e = math.frexp(x)
    return struct.unpack("<I", struct.pack("<f", math.ldexp(round(m * 256), e - 8)))[0] >> 16


class Exact:
    @staticmethod
    def number(x):
        if fp32(x) != x:
            raise Inexact(f"{x} is not FP32")
        return x

    @staticmethod
    def total(terms):
        terms = list(terms)
        parts = [Fraction(t) for t in terms if t]
        if not parts:
            return -0.0 if all(math.copysign(1, t) < 0 for t in terms) else 0.0
        scale = max(p.denominator for p in parts)
        whole = [int(p * scale) for p in parts]
        # Multiples of one quantum, together at most 2^24 of it: no partial sum rounds.
        if sum(map(abs, whole)) > math.gcd(*whole) << 24:
            raise Inexact("a sum that depends on its order")
        return float(Fraction(sum(whole), scale))

    @staticmethod
    def sigmoid(x):
        if x == 0:
            return 0.5
        if x >= 20:
            return 1.0  # exp(-20) is less than a quarter of an ulp of 1
        if x <= -110:
            return 0.0  # exp(110) is infinite
        raise Inexact(f"sigmoid({x})")

    @staticmethod
    def decay(a_log, t):
        if a_log <= -110 and abs(t) < 1000:
            return 1.0  # exp(a_log) is 0
        if a_log == 0 and t <= -110:
            return 1.0  # softplus(t) is 0
        if a_log == 0 and t >= 110:
            return 0.0
        raise Inexact(f"decay({a_log}, {t})")

    @staticmethod
    def inverse_norm(squares):
        if squares == 0:
            return 1.0  # it multiplies zeros only
        m, e = math.frexp(squares)
        if squares < 64 or m != 0.5 or e % 2 == 0:
            raise Inexact(f"1 / sqrt({squares} + 1e-6)")
        return 1 / math.sqrt(squares)  # a power of four that hides the epsilon


class Double:
    number = staticmethod(lambda x: x)
    total = staticmethod(math.fsum)
    sigmoid = staticmethod(lambda x: 1 / (1 + math.exp(-x)))
    decay = staticmethod(lambda a_log, t: math.exp(-math.exp(a_log) * math.log1p(math.exp(t))))
    inverse_norm = staticmethod(lambda squares: 1 / math.sqrt(squares + 1e-6))


def silu(op, x):
    return op.number(x * op.sigmoid(x))


def convolved(op, inputs, weights):
    """SiLU of the causal convolution: `inputs` are a channel's last four, oldest first."""
    return silu(op, op.total(t * w for t, w in zip(inputs, weights)))


def unit(op, vector):
    r = op.inverse_norm(op.total(t * t for t in vector))
    return [op.number(t * r) for t in vector]


def dot(op, a, b):
    return op.total(s * t for s, t in zip(a, b))


def advance(op, S, e, betas, ks, vs, q, gate):
    """The recurrence for one token, in place: decay, then an update for each j that moves S k_j toward v_j by beta_j.
    Returns the gated reads. S has a row for each value; ks and q are unit vectors, q already over sqrt(len(q))."""
    for row in S:
        row[:] = [op.number(s * e) for s in row]
    for beta, k, v in zip(betas, ks, vs):
        for row, target in zip(S, v):
            step = op.number(op.number(target - dot(op, row, k)) * beta)
            row[:] = [op.number(s + step * t) for s, t in zip(row, k)]
    return [op.number(dot(op, row, q) * silu(op, g)) for row, g in zip(S, gate)]


def normed(reads, weights, slack):
    """RMSNorm (epsilon 1e-5) of one head's gated reads, times the output weights, as the BF16 values it may round to if
    FP32 is a relative `slack` off: one value, or two next to a tie."""
    r = 1 / math.sqrt(math.fsum(y * y for y in reads) / len(reads) + 1e-5)
    return [{bf16_bits(y * r * w * (1 - slack)), bf16_bits(y * r * w * (1 + slack))} for y, w in zip(reads, weights)]


def prefill(op, S, q, k, v, gate, conv_q, conv_k, conv_v, x, decay_w, beta_w, a_log, dt_bias):
    """One head over a window. S: the state before it, updated in place.

    q, k[j], v[j]: raw inputs by channel, the three before the window and then one a row. gate, x: by row.
    conv_*: four weights a channel, oldest input first. Yields for each row (e, betas, ks, vs, q, reads)."""
    for r, (g, xr) in enumerate(zip(gate, x)):
        at = lambda inputs, weights: [convolved(op, i[r:r + 4], w) for i, w in zip(inputs, weights)]
        e = op.decay(a_log, op.number(dot(op, decay_w, xr) + dt_bias))
        betas = [op.sigmoid(dot(op, w, xr)) for w in beta_w]
        ks = [unit(op, at(i, w)) for i, w in zip(k, conv_k)]
        vs = [at(i, w) for i, w in zip(v, conv_v)]
        scale = 1 / math.sqrt(len(q))
        qh = [op.number(t * scale) for t in unit(op, at(q, conv_q))]
        yield e, betas, ks, vs, qh, advance(op, S, e, betas, ks, vs, qh, g)
