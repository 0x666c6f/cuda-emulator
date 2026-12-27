# SPDX-License-Identifier: Apache-2.0
"""The slot reduction and its RMSNorm, from their definition: no code of the kernels or of the emulator.

A Python float is FP64. The product of two FP32 values is exact in it. A sum, a quotient or a square root of FP32 values
rounded to FP64 and then to FP32 is the one rounded once, as 53 >= 2 * 24 + 2, unless the result is subnormal. A
subnormal sum is exact; a subnormal quotient or root is refused."""
from array import array
from fractions import Fraction
import math

ABSENT = 0x7FC5A17E  # the first word of a slot that no route wrote


def f32(values):
    return array("f", values)


def words(values):
    return array("I", array("f", values).tobytes())


def one(value):
    if value and abs(value) < 2.0 ** -126:
        raise ArithmeticError("a subnormal quotient")
    return f32([value])[0]


def fused(a, b, c):
    """a * b + c, rounded once to FP32."""
    if not all(map(math.isfinite, (a, b, c))):
        return f32([a * b + c])[0]
    exact, near = Fraction(a) * Fraction(b) + Fraction(c), f32([a * b + c])[0]
    if not math.isfinite(near):
        return near
    word = words([near])[0]  # the FP32 values next to it have the words next to it
    around = [w for w in (word - 1, word, word + 1) if w >= 0 and w & 0x7FFFFFFF < 0x7F800000 and w >> 31 == word >> 31]
    # The nearest, and of two as near the one with the even last place.
    return min(((abs(Fraction(v) - exact), w & 1, v) for w, v in zip(around, array("f", array("I", around).tobytes()))))[2]


def bf16(value):
    """The BF16 word nearest to an FP32 value, ties to even; None for a NaN, whose bits are the machine's."""
    if value != value:
        return None
    word = words([value])[0]
    whole, rest = divmod(word, 65536)
    return whole + (rest > 32768 or (rest == 32768 and whole % 2 == 1))


def factor(total, eps, once):
    """What the sum of a row is multiplied by. `once`: `square += v * v` is one instruction with one rounding, as a device
    compiler makes it."""
    lanes = [0.0] * 256
    for i, v in enumerate(total):  # a thread has every 256th column
        lanes[i % 256] = fused(v, v, lanes[i % 256]) if once else f32([f32([v * v])[0] + lanes[i % 256]])[0]
    mean = 0.0
    for warp in range(0, 256, 32):
        part = lanes[warp:warp + 32]
        while len(part) > 1:  # lanes 16 apart first, then 8, 4, 2 and 1
            half = len(part) // 2
            part = f32([a + b for a, b in zip(part[:half], part[half:])])
        mean = one(mean + part[0])
    root = one(math.sqrt(one(one(mean / len(total)) + eps)))
    return one(1.0 / root) if root else math.inf


def scaled(total, r, weight):
    """The sum of a row times r, then times the weight, in FP32."""
    return f32([a * b for a, b in zip(f32([v * r for v in total]), weight)])


def bf16_values(weight):
    return array("f", array("I", [w << 16 for w in weight]).tobytes())


def reduce(y, weight, rows, top_k, k, eps, skip):
    """y as FP32 words [rows, top_k, k], weight as BF16 words. Returns y and out as they are after the call, and how many
    values of out would change if the squares were added with one rounding."""
    after, out, changed = array("I", y), [], 0
    scale = bf16_values(weight)
    for row in range(rows):
        total = f32([0.0]) * k
        for slot in range(top_k):
            at = (row * top_k + slot) * k
            if y[at] == ABSENT:
                after[at:at + k] = array("I", [0]) * k
            else:
                total = f32([a + b for a, b in zip(total, array("f", y[at:at + k].tobytes()))])
        if not skip:
            twice, once = ([bf16(v) for v in scaled(total, factor(total, eps, o), scale)] for o in (False, True))
            out += twice
            changed += sum(a != b for a, b in zip(twice, once))
    return after, out, changed
