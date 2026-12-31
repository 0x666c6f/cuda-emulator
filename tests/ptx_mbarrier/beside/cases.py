# SPDX-License-Identifier: Apache-2.0
"""python3 -IB cases.py FILE   writes the cases, and expected() counts for each barrier by itself what is missing after each step"""
import random, struct, sys
CASES, BARS, ROUNDS, STEPS, MOST, UNSET = 128, 8, 4, 32, (1 << 20) - 1, 0xDEADBEEF
NOTHING, COMPLETE, COPY, ARRIVE = range(4)


def make():
    """[(for each barrier: arrivals, whether one comes late, bytes), [(what, barrier, bytes, thread)]]. The count of a barrier stays, and the pieces of all barriers are mixed"""
    rng, out = random.Random(20261233), []
    for _ in range(CASES):
        n = [rng.choice([1, 2, 3, rng.randrange(1, 100), rng.randrange(1, MOST), MOST]) for _ in range(BARS)]; rounds = []
        for _ in range(ROUNDS):
            same, bars, todo = rng.choice([0, 0, rng.randrange(1, 1000)]), [], []  # some rounds have equal pieces, so that one could pass for another
            for i in range(BARS):
                pieces = [same or rng.choice([1, 16, rng.randrange(1, 4096), rng.randrange(1, 200000)]) for _ in range(rng.choice([1, 2, 2, 3 if i < 4 else 2]))]; steps = [(COMPLETE, i, k) for k in pieces]; late = rng.randrange(2)
                if late: steps.insert(rng.randrange(len(steps) + 1), (ARRIVE, i, 0))
                if rng.randrange(3) == 0: steps[-1:] = [steps[-1]] if len(steps) > 3 else [steps[-1], (COPY, i, 16 * rng.randrange(1, 17))]
                bars.append((n[i], late, sum(k for _, _, k in steps))); todo.append(steps)
            order = [i for i, s in enumerate(todo) for _ in s]; rng.shuffle(order); steps = [(*todo[i].pop(0), rng.randrange(64)) for i in order]
            while len(steps) < STEPS: steps.insert(rng.randrange(len(steps) + 1), (NOTHING, 0, 0, 0))
            assert len(steps) == STEPS; rounds.append((bars, steps))
        out.append(rounds)
    return out
def packed(cases): return b''.join(struct.pack('<24I', *(x for b in bars for x in b)) + struct.pack(f'<{4 * STEPS}I', *(x for s in steps for x in s)) for rounds in cases for bars, steps in rounds)
def expected(cases, swapped=False):
    source, out = bytes((i * 7 + (i >> 8) * 31 + 1) & 255 for i in range(1024 * 16 + 256)), []
    for b, rounds in enumerate(cases):
        for r, (bars, steps) in enumerate(rounds):
            missing, late, total = [k for _, _, k in bars], [l for _, l, _ in bars], 0
            for what, i, k, _ in steps:
                missing[i] -= k; late[i] -= what == ARRIVE; out.append(sum((not missing[j] and not late[j]) << (j ^ swapped) for j in range(BARS)))
                if what == COPY:
                    at = ((b * ROUNDS + r) * BARS + i) % 1024 * 16
                    for w in struct.unpack(f'<{k // 4}I', source[at:at + k]): total = (total * 33 + w) & 0xFFFFFFFF
            out += [total, UNSET]
    return struct.pack(f'<{len(out)}I', *out)


if __name__ == '__main__': open(sys.argv[1], 'wb').write(packed(make()))
