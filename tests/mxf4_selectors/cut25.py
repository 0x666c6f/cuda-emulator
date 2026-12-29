# SPDX-License-Identifier: Apache-2.0
"""All pairs of raw UE8M0 scale bytes, with an integer reference in units of 2^-256."""
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boundary as ref
import check


def grid(c, terms, top):
    # The largest exponent uses the factors, before normalizing their product.
    mag = c & ~ref.SIGN
    if mag >= ref.INF:
        return c if mag == ref.INF else ref.NAN
    if mag:
        top = max(top, max(1, mag >> 23) - 127)
    # A finer grid leaves every integer untouched.
    step = max(0, 256 + top - 25)

    def cut(x, bits):
        y = abs(x) >> bits << bits
        return -y if x < 0 else y

    total = cut(ref.integer(c), step) + sum(cut(x, step) for x in terms)
    # Truncate down to 24 bits or subnormal spacing. The encoder now has
    # no rounding left to do. Preserve the sign of a nonzero underflow.
    return ref.fp32(cut(total, max(107, abs(total).bit_length() - 24)), total < 0)


def dot(a, b, sa, sb, c):
    if 255 in sa or 255 in sb:
        return ref.NAN
    top = -256
    terms = []
    exponent = (0, 0, 0, 0, 1, 1, 2, 2)
    for k, (x, y) in enumerate(zip(a, b)):
        product = ref.halves(x) * ref.halves(y)
        if product:
            shift = sa[k // 32] + sb[k // 32]
            terms.append(product << shift)
            top = max(top, shift - 254 + exponent[x & 7] + exponent[y & 7])
    return grid(c, terms, top)


def tile(p, q):
    # One 16 by 8 rectangle of the 256 by 256 scale table. XOR changes
    # the second half's exponents and permutes each axis bijectively.
    s = check.SELECT[(p + q) % 32]
    sa = [(i, i ^ 17) for i in range(16 * p, 16 * p + 16)]
    sb = [(j, j ^ 9) for j in range(8 * q, 8 * q + 8)]
    a = [[(3 * i + 5 * k + k // 8 + q) % 16 for k in range(64)] for i in range(16)]
    b = [[(7 * j + 3 * k + k // 16 + p) % 16 for k in range(64)] for j in range(8)]
    seeds = (0, ref.SIGN, 1, ref.NORMAL - 1, ref.NORMAL, ref.SIGN | 1, ref.MAX,
             ref.ONE + 3, 0xbf800001, 0x80800000, 0x7f800123, 0xffc00001,
             ref.INF, ref.SIGN | ref.INF, 0, 0)
    lanes = check.empty()
    check.scales(lanes, s, lambda side, n, h: (sa if side == "A" else sb)[n][h])
    for rows, right in ((a, False), (b, True)):
        for f, row in enumerate(rows):
            for k, value in enumerate(row):
                lane = 4 * (f % 8) + k // 8 % 4
                reg = 4 + k // 32 if right else 2 * (k // 32) + f // 8
                lanes[lane][reg] |= value << (4 * (k % 8))

    def at(i, j):
        c = seeds[(p + q + i + 3 * j) % len(seeds)]
        lanes[4 * (i % 8) + j // 2][8 + 2 * (i // 8) + j % 2] = c
        return dot(a[i], b[j], sa[i], sb[j], c)

    want = check.output(at)
    return check.packet(s, lanes), want


def frames():
    for p in range(16):
        for q in range(32):
            yield (p, q), *tile(p, q)
    for s in (0, 31):
        for case in ref.FINITE + ref.PROFILE:
            sa = [min(254, e + 254) for e, _ in (case.left, case.right)]
            sb = [max(0, e) for e, _ in (case.left, case.right)]
            a, b = zip(*(case.left[1] + case.right[1]))
            pair = (dot(a, b, sa, sb, case.c),
                    dot(a, [v ^ 8 for v in b], sa, sb, case.c ^ ref.SIGN))
            expected = check.output(lambda i, j: ref.NAN if ref.poisoned(case, i, j) else pair[j % 2])
            yield (s, case.name), ref.packet(case, s), expected


def main(exe):
    cases = list(frames())
    ref.check(len(cases) == 576, "frame count")
    result = check.run(exe, "cut25", b"".join(x for _, x, _ in cases))
    ref.check(not result.returncode and not result.stderr and len(result.stdout) == 512 * len(cases),
              (result.returncode, result.stderr, len(result.stdout)))
    for index, (key, _, expected) in enumerate(cases):
        actual = result.stdout[512 * index:512 * (index + 1)]
        if actual != expected:
            for n, (got, want) in enumerate(zip(struct.unpack("<128I", actual), struct.unpack("<128I", expected))):
                if got != want:
                    raise ValueError(f"{key} lane {n // 4} D{n % 4}: expected {want:08x}, got {got:08x}")
    print("cut25: 65536 scale pairs in each half, 576 warps, 73728 words matched")


if __name__ == "__main__":
    main(sys.argv[1])
