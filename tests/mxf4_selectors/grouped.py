# SPDX-License-Identifier: Apache-2.0
"""All pairs of raw UE8M0 scale bytes, with an integer reference in units of 2^-256."""
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boundary as ref
import check


def dot(a, b, sa, sb, c):
    if 255 in sa or 255 in sb or (c & ~ref.SIGN) > ref.INF:
        return ref.NAN
    if (c & ~ref.SIGN) == ref.INF:
        return c
    # Build full precision signed integers on one lattice before truncating.
    shifts = [x + y for x, y in zip(sa, sb)]
    products = [(ref.halves(x) * ref.halves(y)) << shifts[k // 32]
                for k, (x, y) in enumerate(zip(a, b))]
    terms = [sum(products[i:i + 16]) for i in range(0, 64, 16)]
    top = max((shifts[k // 32] for k, product in enumerate(products) if product), default=0) - 254
    if c & ~ref.SIGN:
        top = max(top, max(1, (c & ~ref.SIGN) >> 23) - 127)
        terms.append(ref.integer(c))

    def cut(x, bits):
        y = abs(x) >> bits << bits
        return -y if x < 0 else y

    total = sum(cut(x, 256 + max(-174, top - 35)) for x in terms)
    return ref.fp32(cut(total, max(107, abs(total).bit_length() - 24)))


def probes():
    # A cancelling second half sets top=0. Two contributions of 2^-36
    # survive only if they enter the same group of 16 before alignment.
    cancel = ref.block(0, ref.UNIT, (10, 2))
    for index, result in ((8, 0x2e000000), (15, 0x2e000000), (16, 0), (31, 0)):
        values = [ref.UNIT] + [(0, 0)] * (index - 1) + [ref.UNIT]
        yield f"pair{index}", 0, ref.block(-36, *values), cancel, result
    # Borrow from the least subnormal. At -175 the negative term vanishes.
    for e, result in ((-174, 0), (-175, 1)):
        yield f"floor{e}", 0, ref.TINY, ref.block(e, (10, 2)), result
    yield "zero C", ref.SIGN, ref.TINY, ref.block(-158), 1
    small = ref.block(-36, ref.UNIT)
    yield "cancelled half", 0, small, cancel, 0
    yield "empty half", 0, small, ref.EMPTY, 0x2d800000
    yield "empty first", 0, ref.EMPTY, small, 0x2d800000
    yield "cancel second group", 0, ref.block(0, *([(0, 0)] * 30 + [ref.UNIT, (10, 2)])), small, 0
    yield "cancel across groups", 0, small, ref.block(0, ref.UNIT, *([(0, 0)] * 30), (10, 2)), 0
    disjoint = ref.block(254, *((8, 7), (15, 0)) * 16)
    yield "disjoint masks", 0, disjoint, ref.TINY, 1
    yield "signed zeros", 0, ref.TINY, ref.block(254, *((7, 8),) * 32), 1
    yield "C only", 1, disjoint, disjoint, 1
    yield "all zero", ref.SIGN, disjoint, disjoint, 0
    yield "C sets top", ref.ONE, ref.block(-36, (10, 2)), ref.block(-36), ref.ONE
    yield "C cut", 0xad800000, ref.POW, ref.EMPTY, ref.ONE
    yield "negative underflow", 0, ref.block(-150, (10, 2)), ref.block(-151), 0
    yield "truncate", ref.ONE, ref.block(-24, (3, 2)), ref.EMPTY, ref.ONE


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


def captured():
    # Selector zero, one line per lane: A[4], B[2], SA, SB, C[4], D[4].
    lines = Path(__file__).with_name("grouped_gb10.txt").read_text().splitlines()
    ref.check(len(lines) == 3 * 32, "GB10 lane count")
    for start in range(0, len(lines), 32):
        rows = [tuple(int(w, 16) for w in line.split()) for line in lines[start:start + 32]]
        ref.check(all(len(row) == 16 for row in rows), "GB10 register count")
        packet = check.packet(check.SELECT[0], [row[:12] for row in rows])
        yield ("GB10", start // 32), packet, struct.pack("<128I", *(w for row in rows for w in row[12:]))


def frames():
    yield from captured()
    for p in range(16):
        for q in range(32):
            yield (p, q), *tile(p, q)
    for s in (0, 31):
        for name, c, left, right, word in probes():
            case = ref.Case(name, c, left, right, None, None)
            expected = check.output(lambda i, j: word ^ (ref.SIGN if word and j % 2 else 0))
            yield (s, name), ref.packet(case, s), expected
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
    ref.check(len(cases) == 619, "frame count")
    result = check.run(exe, "grouped", b"".join(x for _, x, _ in cases))
    ref.check(not result.returncode and not result.stderr and len(result.stdout) == 512 * len(cases),
              (result.returncode, result.stderr, len(result.stdout)))
    for index, (key, _, expected) in enumerate(cases):
        actual = result.stdout[512 * index:512 * (index + 1)]
        if actual != expected:
            for n, (got, want) in enumerate(zip(struct.unpack("<128I", actual), struct.unpack("<128I", expected))):
                if got != want:
                    raise ValueError(f"{key} lane {n // 4} D{n % 4}: expected {want:08x}, got {got:08x}")
    print("grouped: 65536 scale pairs in each half, 619 warps, 79232 words matched")


if __name__ == "__main__":
    main(sys.argv[1])
