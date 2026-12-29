"""MXFP4 boundaries. Logical E2M1 pairs and a signed integer lattice of step 2^-256."""
import os
import struct
import subprocess
import sys
from collections import Counter
from typing import NamedTuple

SIGN = 0x80000000
INF = 0x7f800000
MAX = INF - 1
NORMAL = 0x00800000
ONE = 0x3f800000
NAN = 0x7fffffff
POS = (0, 0)  # exact +0 in both polarities


def check(ok, what):
    if not ok:
        raise ValueError(what)


def nearest(x, shift):
    """Round |x| to a multiple of 2^shift. Break midpoint ties at the retained bit."""
    if shift <= 0:
        return x
    q, rem = divmod(abs(x), 1 << shift)
    mid = 1 << (shift - 1)
    if rem > mid or (rem == mid and q & 1):
        q += 1
    return (-q if x < 0 else q) << shift


def wide(x):
    # All nonzero FP64 intermediates in this family are normal, including cancellations.
    check(abs(x).bit_length() <= 530, "FP64 fixture bound")
    return nearest(x, abs(x).bit_length() - 53)


def fp32(x, negative_zero=False):
    sign = SIGN if x < 0 or (not x and negative_zero) else 0
    # Keep 24 bits down to the fixed subnormal spacing 2^(-149+256).
    n = nearest(abs(x), max(107, abs(x).bit_length() - 24))
    if n < (1 << 130):
        return sign | (n >> 107)
    exponent = n.bit_length() - 1 - 256
    if exponent > 127:
        return sign | INF
    return sign | ((exponent + 127) << 23) | ((n >> (exponent + 233)) & 0x7fffff)


def integer(w):
    # Decode finite binary32 into lattice units. Signed zero is carried by the raw word.
    e, frac = divmod(w & 0x7fffffff, 1 << 23)
    check(e < 255, "nonfinite input")
    n = (NORMAL | frac) << (e + 106) if e else frac << 107
    return -n if w & SIGN else n


def halves(code):
    # E2M1 in half-units, by sign, exponent and fraction. Both zeros decode to integer 0.
    e, f = divmod(code & 7, 2)
    magnitude = f if not e else (2 + f) << (e - 1)
    return -magnitude if code & 8 else magnitude


def block(e=0, *pairs):
    """Scale product 2^e. Each pair is two raw four-bit codes, A first."""
    check(-254 <= e <= 254 and len(pairs) <= 32, "block")
    check(all(0 <= a < 16 and 0 <= b < 16 for a, b in pairs), "nibble")
    return e, pairs + ((0, 0),) * (32 - len(pairs))


UNIT = (2, 2)
EMPTY = block()
HALF = block(-150, UNIT)
TINY = block(-149, UNIT)
POW = block(0, UNIT)


class Case(NamedTuple):
    name: str
    c: int
    left: tuple
    right: tuple
    d0: object
    d1: object
    poison: str = "none"


# C and D are raw words in even columns. Odd columns negate B and C.
# A scalar D flips its sign bit. Explicit pairs override this for exact zeros.
FINITE = (
    Case("zero", 0, block(254, *((8, 2),)*32), block(254, *((8, 2),)*32), POS, POS),
    Case("floor", 0, block(-254, UNIT), EMPTY, 0, POS),
    Case("dense_floor", 0, block(-254, *(UNIT,)*32), block(-254, *(UNIT,)*32), 0, 0),
    Case("min", 0, block(-147, (1, 1)), EMPTY, 1, 1),
    Case("odd", 1, HALF, EMPTY, 2, 1),
    Case("three", SIGN | 1, EMPTY, block(-150, (5, 2)), 0, 1),
    Case("below", SIGN | 1, HALF, EMPTY, SIGN, SIGN | 1),
    Case("lost_pair", 0, block(-150, UNIT, UNIT), EMPTY, 1, POS),
    Case("edge", NORMAL - 1, EMPTY, HALF, NORMAL, NORMAL - 1),
    Case("up", NORMAL - 1, TINY, EMPTY, NORMAL, NORMAL),
    Case("down", NORMAL, EMPTY, block(-149, (10, 2)), NORMAL - 1, NORMAL - 1),
    Case("residue", SIGN | (NORMAL - 1), block(-126, UNIT), EMPTY, 1, 1),
    Case("endpoints", SIGN | ONE, POW, block(0, (4, 2)), 0x40000000, 0x40000000),
    Case("first64", SIGN | ONE, POW, block(-54, UNIT), POS, 0x24800000),
    Case("second64", ONE, block(-24, UNIT), block(-60, UNIT), ONE, ONE),
    Case("mix", SIGN | ONE, POW, block(-24, UNIT), 0x33800000, 0x33800000),
    Case("top", MAX - 1, block(104, UNIT), EMPTY, MAX, MAX),
    Case("even_cap", MAX - 1, EMPTY, block(103, UNIT), MAX - 1, MAX - 1),
    Case("lost_c", 1, block(127, UNIT), block(127, (10, 2)), 1, POS),
    Case("wrap", 0, block(2, UNIT), EMPTY, 0x40800000, 0x40800000),
    Case("near", 0, EMPTY, block(-151, (5, 2)), 1, 1),
    Case("clean", 0, HALF, HALF, 1, POS),
    Case("ignored", 0, HALF, HALF, 1, POS, "unused"),
    Case("selected", 0, HALF, HALF, 1, POS, "selected"),
)

# Conditional IEEE profile only. No ordinary CTest invokes a caller on these inputs.
PROFILE = (
    Case("three_eighths", MAX, block(101, (5, 2)), EMPTY, MAX, MAX),
    Case("predecessor", MAX, block(75, (10, 2)), block(103, UNIT), MAX, INF),
    Case("threshold", MAX, block(103, UNIT), EMPTY, INF, INF),
    Case("next", MAX, EMPTY, block(104, UNIT), INF, INF),
    Case("product0", SIGN | MAX, block(128, UNIT), EMPTY, 0x73800000, INF),
    Case("product1", SIGN | MAX, EMPTY, block(128, UNIT), 0x73800000, INF),
    Case("maxpair", 0, block(254, UNIT), block(254, UNIT), INF, INF),
    Case("recover", MAX, block(103, UNIT), block(103, (10, 2)), MAX, INF),
)


def products(case, odd, narrow=False):
    # Two factors in half-units give a quarter. Two scales give 2^(S-254).
    # In 2^-256 units the integer product therefore shifts by the unsigned byte sum S.
    out = []
    for e, pairs in (case.left, case.right):
        shift = e + 254
        if narrow:
            shift &= 255
        out.extend((halves(a) * halves(b) * (-1 if odd else 1)) << shift for a, b in pairs)
    return out


def flush(w):
    return w & SIGN if (w & 0x7fffffff) < NORMAL else w


def serial(c, terms, variant="", bounded=False):
    state = c
    for p in terms:
        if bounded:
            check(abs(p) <= integer(MAX), "out-of-range product in finite series")
        if variant == "deferred":
            # Keep the product in FP64, add C in FP64, then narrow the state per k.
            state = fp32(wide(integer(state) + p))
        elif variant == "fused":
            # Round the exact product plus the current FP32 value once per k.
            # An exact zero product here is +0 (E2M1 zeros lost their sign).
            state = fp32(integer(state) + p)
        else:
            term = fp32(p)
            if variant == "flush_product":
                term = flush(term)
            if (term & 0x7fffffff) == INF:
                return term  # profile has no opposing infinite products
            total = integer(state) + integer(term)
            if bounded:
                check(abs(total) <= integer(MAX), "out-of-range add in finite series")
            state = fp32(total, state == term == SIGN)
        if (state & 0x7fffffff) == INF:
            return state
    return state


def grouped(c, terms, variant="", bounded=False):
    x, y = sum(terms[:32]), sum(terms[32:])
    check(wide(x) == x and wide(y) == y, "inexact half")
    if variant == "half":
        # Cast each half before accumulating from +0 in FP64.
        x, y = integer(fp32(x)), integer(fp32(y))
    z = wide(x + y)
    if variant == "mix":
        word = fp32(z)
        return fp32(wide(integer(word) + integer(c)), word == c == SIGN)
    total = wide(z + integer(c))
    if bounded:
        check(abs(total) <= integer(MAX), "out-of-range result in finite series")
    return fp32(total)


def anchors(case, odd, bounded):
    c = case.c ^ (SIGN if odd else 0)
    terms = products(case, odd)
    actual = grouped(c, terms, bounded=bounded), serial(c, terms, bounded=bounded)
    for mode, anchor in enumerate((case.d0, case.d1)):
        expected = anchor[odd] if isinstance(anchor, tuple) else anchor ^ (SIGN if odd else 0)
        check(actual[mode] == expected, (case.name, odd, mode, hex(expected), hex(actual[mode])))
    return c, terms, actual


def mutations(c, terms, case, odd, actual):
    exact = fp32(integer(c) + sum(terms))
    narrow = products(case, odd, True)
    return {
        "once0": (0, exact), "once1": (1, exact),
        "fused1": (1, serial(c, terms, "fused")),
        "deferred1": (1, serial(c, terms, "deferred")),
        "half0": (0, grouped(c, terms, "half")),
        "mix0": (0, grouped(c, terms, "mix")),
        "narrow0": (0, grouped(c, narrow)), "narrow1": (1, serial(c, narrow)),
        "flush0": (0, flush(actual[0])), "flush1": (1, flush(actual[1])),
        "product_ftz1": (1, serial(c, terms, "flush_product")),
    }


def poisoned(case, row, col):
    return case.poison == "selected" and (row == 13 or col == 6)


def oracle():
    check((len(FINITE), len(PROFILE)) == (24, 8), "case inventory")
    check(len({case.name for case in FINITE + PROFILE}) == 32, "duplicate case")
    counts = Counter()
    overflow_changes = Counter()
    for case in FINITE + PROFILE:
        for odd in (0, 1):
            c, terms, actual = anchors(case, odd, case in FINITE)
            fused = serial(c, terms, "fused")
            check(fused == serial(c, terms, "deferred"), (case.name, "rounded FP64 step"))
            if case in PROFILE:
                # A product overflow is recoverable by a single rounded multiply-add.
                check(fused == (actual[0] if case.name in ("product0", "product1") else actual[1]),
                      (case.name, "profile fused"))
                overflow_changes["fused1"] += 64 * (fused != actual[1])
                overflow_changes["mode_delta"] += 64 * (actual[0] != actual[1])
                continue
            weight = sum(not poisoned(case, i, j) for i in range(16) for j in range(odd, 8, 2))
            counts["mode_delta"] += weight * (actual[0] != actual[1])
            for name, (mode, word) in mutations(c, terms, case, odd, actual).items():
                counts[name] += weight * (word != actual[mode])
    expected = dict(mode_delta=1321, once0=256, once1=1321, fused1=512, deferred1=512, half0=1001, mix0=640,
                    narrow0=256, narrow1=384, flush0=1257, flush1=1024, product_ftz1=640)
    check(dict(counts) == expected, ("changed words per selector", counts, expected))
    check(dict(overflow_changes) == dict(fused1=256, mode_delta=512), overflow_changes)
    return {"finite": dict(counts), "conditional": dict(overflow_changes)}


def packet(case, selector):
    """Populate logical rows and columns. No register index enters the arithmetic oracle."""
    byte, ta, tb = {0: (0, 0, 0), 31: (2, 1, 3)}[selector]
    fill = 0x7f7f7f7f if case.poison == "none" else 0xffffffff
    lanes = [[0] * 6 + [fill, fill] + [0] * 4 for _ in range(32)]
    for h, (e, pairs) in enumerate((case.left, case.right)):
        sa, sb = min(254, e + 254), max(0, e)
        if h:
            sa, sb = sb, sa
        check(sa + sb == e + 254, "scale decomposition")
        shift = 8 * (byte + h)
        mask = 255 << shift
        for row in range(16):
            t = 4 * (row % 8) + 2 * ta + row // 8
            value = 255 if case.poison == "selected" and row == 13 and h == 0 else sa
            lanes[t][6] = (lanes[t][6] & ~mask) | (value << shift)
        for col in range(8):
            t = 4 * col + tb
            value = 255 if case.poison == "selected" and col == 6 and h == 1 else sb
            lanes[t][7] = (lanes[t][7] & ~mask) | (value << shift)
        for k, (a, b) in enumerate(pairs):
            offset = 4 * (k % 8)
            for row in range(16):
                lanes[4 * (row % 8) + k // 8][2 * h + row // 8] |= a << offset
            for col in range(8):
                lanes[4 * col + k // 8][4 + h] |= (b ^ (8 * (col % 2))) << offset
    for row in range(16):
        for col in range(8):
            lanes[4 * (row % 8) + col // 2][8 + 2 * (row // 8) + col % 2] = case.c ^ (SIGN * (col % 2))
    return struct.pack("<385I", selector, *(w for lane in lanes for w in lane))


def expected_words(case, mode):
    pair = [anchors(case, odd, case in FINITE)[2][mode] for odd in (0, 1)]
    for lane in range(32):
        for reg in range(4):
            i, j = lane // 4 + 8 * (reg // 2), 2 * (lane % 4) + reg % 2
            yield NAN if poisoned(case, i, j) else pair[j % 2]


def compare(records, mode, raw, expected, scope):
    check(len(raw) == 512 * len(records), (scope, mode, "bytes", len(raw), 512 * len(records)))
    for index, ((got,), want) in enumerate(zip(struct.iter_unpack("<I", raw), expected)):
        if got != want:
            frame, off = divmod(index, 128)
            selector, case = records[frame]
            raise ValueError(f"{scope} mode {mode} selector {selector} {case.name} lane {off//4} "
                             f"D{off%4}: expected {want:08x}, got {got:08x}")


def run(scope, exe):
    cases = FINITE if scope == "finite" else PROFILE
    records = [(s, case) for s in (0, 31) for case in cases]
    data = b"".join(packet(case, s) for s, case in records)
    check(len(data) == 1540 * len(records), "packet size")
    env = dict(os.environ, CUDA_EMU_BLOCK_ORDER="ascending", CUDA_EMU_WARP_ORDER="ascending")
    for mode in (0, 1):
        words = [w for _, case in records for w in expected_words(case, mode)]
        check(len(words) == 128 * len(records), "word count")
        check(words.count(NAN) == (46 if scope == "finite" else 0), "selected scale mask")
        p = subprocess.run([exe, str(mode)], input=data, capture_output=True, timeout=20, env=env)
        check(p.returncode == 0 and not p.stderr, (scope, mode, p.returncode, p.stderr[:512]))
        compare(records, mode, p.stdout, words, scope)
        print(f"{scope} mode {mode}: {len(records)} warps, {len(words)} raw D words matched")


if __name__ == "__main__":
    if sys.argv[1:] == ["oracle"]:
        print("Predicted differences per selector:", oracle())
    elif len(sys.argv) == 3 and sys.argv[1] in ("finite", "profile"):
        oracle()
        run(sys.argv[1], sys.argv[2])
    else:
        sys.exit("usage: boundary.py oracle | finite EXE | profile EXE")
