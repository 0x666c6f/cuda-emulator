# SPDX-License-Identifier: Apache-2.0
"""One token through one gated delta-product mixer, in scalar Python from its published equations.

It shares no code with the kernel and knows nothing of threads, segments or the order of a sum. What makes its results
comparable is the arithmetic it is given:

Exact   refuses a sum unless FP32 gives the same result in every order, and a curve unless FP32 has its value exactly.
        What it returns is then the one right answer, to the bit.
Double  is plain FP64: the reference for ordinary inputs, within a bound."""

from fractions import Fraction
import math
import struct


class Inexact(Exception):
    """The inputs do not have one FP32 answer."""


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16_bits(x, margin):
    """x rounded to BF16. Refused within a relative `margin` of a tie, where an error of FP32 could decide."""
    if x == 0:
        return 0x8000 if math.copysign(1, x) < 0 else 0
    m, e = math.frexp(abs(x))
    scaled = m * 256
    if abs(scaled - math.floor(scaled) - 0.5) <= margin * scaled:
        raise Inexact(f"{x} is next to a BF16 tie")
    value = math.copysign(math.ldexp(round(scaled), e - 8), x)
    return struct.unpack("<I", struct.pack("<f", value))[0] >> 16


class Exact:
    @staticmethod
    def of(x):
        if f32(x) != x:
            raise Inexact(f"{x} is not FP32")
        return x

    @classmethod
    def mul(cls, a, b):
        return cls.of(a * b)  # FP64 holds a product of two FP32 values

    @staticmethod
    def total(terms):
        """Every term is a multiple of one quantum, and their sizes add up to at most 2^24 of it: no partial sum rounds."""
        parts = [Fraction(t) for t in terms if t]
        if not parts:
            return -0.0 if all(math.copysign(1, t) < 0 for t in terms) else 0.0
        scale = max(p.denominator for p in parts)
        whole = [int(p * scale) for p in parts]
        quantum = math.gcd(*whole)
        if sum(abs(w) for w in whole) > quantum << 24:
            raise Inexact("a sum that depends on its order")
        return float(Fraction(sum(whole), scale))

    @staticmethod
    def sigmoid(x):
        if x == 0:
            return 0.5
        if x >= 20:
            return 1.0  # 1 + exp(-20) is 1 in FP32
        if x <= -104:
            return 0.0  # exp(104) is infinite
        raise Inexact(f"sigmoid({x})")

    @staticmethod
    def decay(t, a_log):
        if a_log <= -104:
            return 1.0  # exp(a_log) is 0
        if a_log == 0 and t == 0:
            return 0.5  # exp(-log 2)
        if a_log == 0 and t >= 104:
            return 0.0
        raise Inexact(f"decay({t}, {a_log})")

    @staticmethod
    def inverse_norm(squares):
        if squares == 0:
            return 0.0  # multiplies zeros only
        if squares < 64 or math.frexp(squares)[0] != 0.5 or math.frexp(squares)[1] % 2 == 0:
            raise Inexact(f"1/sqrt({squares} + 1e-6)")
        return 1 / math.sqrt(squares)  # a power of four that hides 1e-6


class Double:
    of = staticmethod(lambda x: x)
    mul = staticmethod(lambda a, b: a * b)
    total = staticmethod(math.fsum)
    sigmoid = staticmethod(lambda x: 1 / (1 + math.exp(-x)))
    decay = staticmethod(lambda t, a_log: math.exp(-math.exp(a_log) * math.log1p(math.exp(t))))
    inverse_norm = staticmethod(lambda squares: 1 / math.sqrt(squares + 1e-6))


def apply(op, S, e, updates):
    """S <- e S, then S[a, b] += v'[a] k^[b] for each update: also how a stored record is applied."""
    for row in S:
        row[:] = [op.mul(s, e) for s in row]
    for kh, vp in updates:
        for row, v in zip(S, vp):
            row[:] = [op.of(s + v * k) for s, k in zip(row, kh)]


def head(op, S, window, q, k, v, gate, conv_q, conv_k, conv_v, x, decay_w, beta_w, a_log, dt_bias, o_norm, margin):
    """One head and one token. Updates S and the windows in place; returns out (BF16 bits), the gated read and (e, updates).

    q, k[j], v[j], gate: raw inputs. conv_*: four weights a channel, oldest input first. window: the three inputs before,
    by the same names."""
    def silu(t):
        return op.mul(t, op.sigmoid(t))

    def conv(name, inputs, weights):
        result = []
        for past, new, w in zip(window[name], inputs, weights):
            taps = past + [new]
            result.append(silu(op.total([t * wi for t, wi in zip(taps, w)])))
            past[:] = taps[1:]
        return result

    def normal(vector):
        r = op.inverse_norm(op.total([t * t for t in vector]))
        return [op.mul(t, r) for t in vector]

    def dot(a, b):
        return [s * t for s, t in zip(a, b)]

    qh = [op.mul(t, 1 / math.sqrt(len(q))) for t in normal(conv("q", q, conv_q))]
    e = op.decay(op.total(dot(decay_w, x) + [dt_bias]), a_log)
    apply(op, S, e, [])
    updates = []
    for j, (kj, vj) in enumerate(zip(k, v)):
        kh = normal(conv(("k", j), kj, conv_k[j]))
        value = conv(("v", j), vj, conv_v[j])
        beta = op.sigmoid(op.total(dot(beta_w[j], x)))
        vp = [op.mul(op.of(t - op.total(dot(row, kh))), beta) for t, row in zip(value, S)]
        apply(op, S, 1.0, [(kh, vp)])
        updates.append((kh, vp))
    y = [op.mul(op.total(dot(row, qh)), silu(g)) for row, g in zip(S, gate)]
    # Per head, after the gate. Not exact in FP32, so the margin decides whether BF16 has one answer.
    r = 1 / math.sqrt(math.fsum(t * t for t in y) / len(y) + 1e-5)
    return [bf16_bits(t * r * o, margin) for t, o in zip(y, o_norm)], y, (e, updates)
