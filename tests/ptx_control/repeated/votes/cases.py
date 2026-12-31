# SPDX-License-Identifier: Apache-2.0
"""python3 -IB cases.py FILE   writes who says yes, and expected() has the answer of each turn"""
import random, struct, sys
SIZES, BLOCKS, TURNS, UNSET = (32, 64, 96, 256, 1024), 10, 40, 0xDEADBEEF


def make():
    """For each size and block the threads whose predicate is true, behind its negation where the form has one. Two of three turns are the close ones: all or all but one for `and`, nobody or one for `or`. The one is the first thread, the last, or any"""
    rng, out = random.Random(20261230), {}
    for n in SIZES:
        for b in range(BLOCKS):
            turns = []
            for turn in range(TURNS):
                one = {rng.choice([0, n - 1, rng.randrange(n), rng.randrange(n)])}; every = set(range(n)); near = [every, every - one] if b % 5 < 3 else [set(), one]
                turns.append(rng.choice(near) if turn % 3 else rng.choice([set(), one, every - one, every, set(rng.sample(range(n), rng.randrange(1, n)))]))
            out[n, b] = turns
    return out
def packed(cases):
    out = []
    for (n, b), turns in cases.items():
        for yes in turns:
            if b % 5 in (1, 4): yes = set(range(n)) - yes  # the form negates it again
            out.append(struct.pack("<32I", *(sum(1 << i for i in range(32) if 32 * w + i in yes) for w in range(32))))
    return b"".join(out)
def answers(n, b, turns, wrong=False): return [len(y) == n if (b % 5 < 3) != wrong else len(y) > 0 for y in turns]
def expected(cases, wrong=False): return b"".join(struct.pack("<II", a, UNSET) * n for (n, b), turns in cases.items() for a in answers(n, b, turns, wrong))


if __name__ == "__main__": open(sys.argv[1], "wb").write(packed(make()))
