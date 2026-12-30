# SPDX-License-Identifier: Apache-2.0
"""python3 -IB cases.py FILE   writes who says yes, and expected() counts it"""
import random, struct, sys
SIZES, BLOCKS, TURNS, UNSET = (32, 64, 96, 256, 1024), 6, 40, 0xDEADBEEF


def make():
    """For each size, block and turn the threads that say yes: nobody, all, one, all but one, one of each warp, one warp, or any number of scattered ones. Two turns that follow each other never have the same count, and a block has at least 12 different ones"""
    rng, out = random.Random(20261230), {}
    for n in SIZES:
        for b in range(BLOCKS):
            turns, last = [], None
            while len(turns) < TURNS:
                k = rng.randrange(9)
                yes = [set(), set(range(n)), {rng.randrange(n)}, set(range(n)) - {rng.randrange(n)}, {w * 32 + rng.randrange(32) for w in range(n // 32)}, set(range(32 * (w := rng.randrange(n // 32)), 32 * w + 32))][k] if k < 6 else set(rng.sample(range(n), rng.randrange(n + 1)))
                if len(yes) != last: turns.append(yes); last = len(yes)
            assert len({len(y) for y in turns}) >= 12; out[n, b] = turns
    return out
def packed(cases): return b"".join(struct.pack("<32I", *(sum(1 << i for i in range(32) if 32 * w + i in yes) for w in range(32))) for turns in cases.values() for yes in turns)
def expected(cases, stale=False):
    out = []
    for (n, b), turns in cases.items():
        counts = [n - len(y) if b % 3 == 1 else len(y) for y in turns]
        if stale: counts = [0] + counts[:-1]
        for c in counts: out.append(struct.pack("<II", c, UNSET) * n)
    return b"".join(out)


if __name__ == "__main__": open(sys.argv[1], "wb").write(packed(make()))
