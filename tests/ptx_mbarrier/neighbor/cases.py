# SPDX-License-Identifier: Apache-2.0
"""python3 -IB cases.py FILE   writes the cases, and expected() works out what must come out: a barrier knows nothing of the word beside it"""
import random, struct, sys
CASES, ROUNDS, MOST = 1024, 6, (1 << 20) - 1


def make():
    """(counts of the two neighbors, [(their arrivals, drops and bytes, new counts, arrivals left behind)])"""
    rng, out = random.Random(20261232), []
    count = lambda: rng.choice([2, 3, rng.randrange(2, 40), rng.randrange(2, 40), rng.randrange(40, MOST), MOST])
    for _ in range(CASES):
        n = first = [count(), count()]; rounds = []
        for _ in range(ROUNDS):
            sides = []
            for i in (0, 1):
                a = rng.choice([1, n[i] - 1, rng.randrange(1, n[i])]); d = rng.choice([0, 0, 1, rng.randrange(a + 1)]); d = d if n[i] - d > 1 else 0
                sides.append((a, d, rng.choice([0, 0, 1, rng.randrange(1, MOST)])))
            new = [count(), count()]; rounds.append((sides, new, [rng.choice([0, 1, rng.randrange(k)]) for k in new])); n = [n[i] - sides[i][1] for i in (0, 1)]
        out.append((first, rounds))
    return out
def packed(cases): return b''.join(struct.pack('<2I', *n) + b''.join(struct.pack('<10I', *s[0], *s[1], *new, *again) for s, new, again in rounds) for n, rounds in cases)
def expected(cases, forgets=False):
    out = []
    for n, rounds in cases:
        for r, (sides, new, _) in enumerate(rounds):
            p, w = r & 1, [7, 0]
            for i in range(4): w[1] = w[1] << 2 | ((1 if not p else 2) if i in (0, 2) else 1)  # the phase before has ended, the one that goes on has not
            for i, (a, d, k) in enumerate(sides):
                left = n[i] - a; n = [x - d * (j == i) for j, x in enumerate(n)]
                w += [n[i] if forgets and not i and not k and not p else left, int(not k), 1]
            out += [*w, new[0], 1, new[1], 1]
    return struct.pack(f'<{len(out)}I', *out)


if __name__ == '__main__': open(sys.argv[1], 'wb').write(packed(make()))
