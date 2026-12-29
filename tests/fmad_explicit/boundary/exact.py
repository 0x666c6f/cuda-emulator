"""Finite FP16/BF16 arithmetic with fractions and explicit signed zero."""
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product
from pathlib import Path
import struct
import subprocess
import sys

SIGN = 0x8000


@cache
def decode(w, mantissa):
    exponent, low = divmod(w & 0x7fff, 1 << mantissa)
    bias = (1 << (14 - mantissa)) - 1
    assert exponent <= 2*bias
    magnitude = Fraction(low + ((1 << mantissa) if exponent else 0)) * Fraction(2)**(
        max(exponent, 1) - bias - mantissa)
    return -magnitude if w & SIGN else magnitude


@cache
def nearest(value, mantissa, zero_sign=0):
    if not value:
        return zero_sign
    sign = SIGN if value < 0 else 0
    magnitude = abs(value)
    low, high = 0, 0x7fff - (1 << mantissa)
    assert magnitude <= decode(high, mantissa)
    while low < high:
        mid = (low + high + 1) // 2
        if decode(mid, mantissa) <= magnitude:
            low = mid
        else:
            high = mid - 1
    if magnitude == decode(low, mantissa):
        return sign | low
    delta = magnitude - decode(low, mantissa)
    next_delta = decode(low + 1, mantissa) - magnitude
    return sign | (low + int(delta > next_delta or (delta == next_delta and low & 1)))


@cache
def expected(a, b, c, mantissa, split):
    p = decode(a, mantissa) * decode(b, mantissa)
    psign = (a ^ b) & SIGN
    if split:
        pword = nearest(p, mantissa, psign)
        p, psign = decode(pword, mantissa), pword & SIGN
    z = decode(c, mantissa)
    zero_sign = (psign & c) if p == z == 0 else 0
    return nearest(p + z, mantissa, zero_sign)


def corpus(mantissa):
    normal = 1 << mantissa
    bias = (1 << (14 - mantissa)) - 1
    one = bias * normal
    half = one - normal
    factors = [half - normal, half - 1, half, half + 1, one - 1, one, one + 1,
               one + normal // 2, one + normal]
    edges = [0, 1, 2, 3, normal // 2 - 1, normal // 2, normal // 2 + 1,
             normal - 2, normal - 1, normal, normal + 1, normal + 2]
    # All zero sign combinations, including either signed zero as either product operand.
    zeros = sorted({(x | sa, y | sb, sz)
                    for x, y in ((0, 0), (0, one), (one, 0), (0, 1), (1, 0))
                    for sa, sb, sz in product((0, SIGN), repeat=3)})
    near = sorted({(x | sx, y | sy, z | sz)
                   for x, y, z in product(edges, factors, edges)
                   for sx, sy, sz in product((0, SIGN), repeat=3)
                   if x and (z or not sy)})
    pairs = []
    for i, a in enumerate(near):
        b = zeros[i % len(zeros)]
        pairs.extend((a + b, b + a))
    # Every subnormal mantissa through the boundary, paired with a contrasting sign.
    for q in range(1, normal + 2):
        a = (q, half, 1)
        b = (q | SIGN, half, SIGN | 1)
        pairs.extend((a+b, b+a))
    return list(dict.fromkeys(pairs))


def classification(w, m):
    magnitude = w & 0x7fff
    if magnitude == 0:
        return "-zero" if w & SIGN else "+zero"
    return "subnormal" if magnitude < 1 << m else "normal"


def main():
    binary, arm = Path(sys.argv[1]), sys.argv[2]
    for name, m in (("fp16", 10), ("bf16", 7)):
        cases = corpus(m)
        first_normal = 1 << m
        one = ((1 << (14 - m)) - 1) * first_normal
        half = one - first_normal
        vectors = {row[i:i+3] for row in cases for i in (0, 3)}
        witnesses = (
            ((0x8001, half, 0), 0x8000, 0),
            ((1, half, 1), 2, 1),
            ((first_normal, one - 1, 1), first_normal, first_normal + 1),
        )
        for operands, fused, split in witnesses:
            assert operands in vectors
            assert expected(*operands, m, False) == fused
            assert expected(*operands, m, True) == split
        data = b"".join(struct.pack("<6H", *row) for row in cases)
        output = subprocess.run([binary.resolve(), name], input=data, capture_output=True, check=True).stdout
        if len(output) != 16 * len(cases):
            raise ValueError(f"{name}: unexpected byte count")
        categories = Counter()
        changes = Counter()
        substitutions = Counter()
        for row, actual in zip(cases, struct.iter_unpack("<8H", output), strict=True):
            f = tuple(expected(*row[k:k+3], m, False) for k in (0, 3))
            s = tuple(expected(*row[k:k+3], m, True) for k in (0, 3))
            nominal = f + f + s + s
            modeled = s*4 if arm == "split" else f*4 if arm == "fused" else nominal
            if actual != modeled:
                raise ValueError(f"{name} {arm} {row}: {actual} vs {modeled}")
            categories.update(classification(w, m) for w in nominal)
            substitutions.update(i for i, (a, b) in enumerate(zip(actual, nominal)) if a != b)
            for a, b in zip(f, s):
                if a != b:
                    changes[classification(a, m), classification(b, m)] += 1
        assert set(categories) == {"-zero", "+zero", "subnormal", "normal"}
        assert changes["-zero", "+zero"] and changes["subnormal", "subnormal"]
        assert substitutions.keys() == (set(range(4)) if arm == "split" else
                                        set(range(4, 8)) if arm == "fused" else set())
        assert len(set(substitutions.values())) == (0 if arm == "normal" else 1)
        print(f"{name} {arm}: {len(cases)} paired rows, {len(output)//2} words, categories {dict(categories)}")
        print(f"{name} differing fused/split lane words: {changes.total()} {dict(sorted(changes.items()))}")
        print(f"{name} substitution mismatches across scalar and packed outputs: {substitutions.total()}")


if __name__ == "__main__":
    main()
