# SPDX-License-Identifier: Apache-2.0
"""python3 -IB cases.py FILE   writes the cases for the fixture's program. Counted lane by lane, expected() says what must come out."""
import random, struct, sys
LANES, BLOCKS, UNSET, OPS = 64, 160, 0xDEADBEEF, ("all", "any", "uni", "ballot")
YES = [1, 2, -1, -2**31, 256, 65536, 2**31 - 1]


def make():
    """For each lane (mask, three votes, three predicates, the votes by itself before each). In each warp two to six scattered groups, or lanes in turn, with at least two different first votes. In every third warp some lanes do not vote."""
    rng, lanes = random.Random(20261230), []
    for warp in range(2 * BLOCKS):
        order = list(range(32)); rng.shuffle(order)
        if warp % 3 == 0: order = order[:rng.choice([5, 9, 16, 27])]
        n = rng.randint(2, 6); parts = [sorted(order[i::n]) for i in range(n)] if warp % 4 else [list(range(i, 32, n)) for i in range(n)]
        if warp % 5 == 1 and len(order) > 8: parts = [order[:1], order[1:4], order[4:]]  # one lane, three, and the rest
        first = rng.sample(range(4), 4); mine = [(0, [4, 4, 4], [0, 0, 0], [0, 0, 0])] * 32
        for g, part in enumerate(p for p in parts if p):
            ops = [first[g % 4], rng.randrange(4), rng.randrange(4)]; count = rng.randint(1, 3); ops = [o if r < count else 4 for r, o in enumerate(ops)]
            style = [rng.randrange(4) for _ in range(3)]; one = [rng.choice(part) for _ in range(3)]
            for i in part:  # nobody, everybody, one lane, any
                yes = [(0, rng.choice(YES), rng.choice(YES) if i == one[r] else 0, rng.choice([0, rng.choice(YES)]))[style[r]] for r in range(3)]
                mine[i] = (sum(1 << k for k in part), ops, yes, [rng.choice([0, 0, 0, 1, 3]) for _ in range(3)])
        lanes += mine
    return lanes


def packed(lanes): return b"".join(struct.pack("<4I3iI", m, *ops, *yes, a[0] | a[1] << 2 | a[2] << 4) for m, ops, yes, a in lanes)
def expected(lanes, wrong=False):
    out = []
    for at, (mask, ops, own, alone) in enumerate(lanes):
        if wrong and mask & 32: mask = 32 if at % 32 == 5 else mask & ~32
        members = [k for k in range(32) if mask >> k & 1]; answers = [UNSET] * 5
        for r in range(3 if mask else 0):
            if ops[r] == 4: break
            answers[3] = answers[3] % UNSET + alone[r] * (own[r] != 0)
            yes = [k for k in members if lanes[at // 32 * 32 + k][2][r]]
            answers[r] = (int(len(yes) == len(members)), int(bool(yes)), int(len(yes) in (0, len(members))), sum(1 << k for k in yes))[ops[r]]
        out += answers
    return struct.pack(f"<{len(out)}I", *out)


if __name__ == "__main__": open(sys.argv[1], "wb").write(packed(make()))
