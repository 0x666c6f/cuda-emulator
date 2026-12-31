# SPDX-License-Identifier: Apache-2.0
"""The cases of main.cu and, by a rule of its own, the words that each look has to find. FLIES stands for one in flight."""
import array, random, struct
DEPTHS = 0, 1, 7, 8, 9, 15, 16, 31, 32, 33, 62, 63, 64, 65, 1000, -1
LANES, SLOTS, FIRST, BLOCKS, FLIES = 64, 10, 72, 16, 0xEEEEEEEE


def left(how, n): return (n if 0 <= n <= 63 else 63) if how == 0 else (n if 0 <= n <= 7 else 8)  # of PTX, and of CUDA's function


def make():
    draw, out = random.Random(63), []
    for how in range(2):
        for me in range(BLOCKS * LANES):
            depth = DEPTHS[me % 16], DEPTHS[me // 16 % 16]; more = draw.randrange(6); total = FIRST + more
            # The last group that each wait brings and the first that it leaves, and others next to them
            near = [t - 1 - left(how, d) + k for t, d in ((FIRST, depth[0]), (total, depth[1])) for k in (0, 1, -1)]
            some = list(dict.fromkeys(g for g in near if 0 <= g < FIRST))[:8]
            while len(some) < 8:
                g = draw.randrange(FIRST)
                if g not in some: some.append(g)
            late = [draw.randrange(FIRST, total) if more and draw.random() < .8 else -1 for _ in range(2)]
            out.append((*depth, *(left(how, d) for d in depth), *sorted(some), *late, more))
    return out


def packed(cases): return b"".join(struct.pack("15i", *c) for c in cases)


def rule(cases, deeper=False):
    out = array.array("I"); half = len(cases) // 2
    def row(i, look):
        how = i >= half; me = i - how * half; c = cases[i]; group, more = c[4:14], c[14]
        stay = [left(how, n + 1 if deeper and 0 <= n <= 62 else n) for n in c[:2]]
        words = [0xC0000000 + (me << 8) + k & 0xFFFFFFFF for k in range(4 + 8 * SLOTS)]
        for s, g in enumerate(group):
            if g < 0 or look == 0 and g >= FIRST: continue
            there = look == 3 or g < FIRST and FIRST - 1 - g >= stay[0] or look > 0 and FIRST + more - 1 - g >= stay[1]
            words[4 + 8 * s:8 + 8 * s] = [(4 * (SLOTS * i + s) + k + 1) * 0x9E3779B1 & 0xFFFFFFFF if there else FLIES for k in range(4)]
        return words
    for i in range(len(cases)):
        beside = i // LANES * LANES + (i % LANES + 33) % LANES
        for look, of in enumerate((i, i, beside, beside)): out.extend(row(of, look))
    return out
