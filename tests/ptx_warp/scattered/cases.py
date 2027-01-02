# SPDX-License-Identifier: Apache-2.0
"""python3 -IB cases.py FILE   writes the cases. The answers are counted here from the text of PTX, lane by lane"""
import random, struct, sys
WAYS, EACH, UNSET = ("idx", "up", "down", "bfly"), 384, 0xDEADBEEF


def answer(way, lane, b, c):
    """The lane that is read, and the predicate. c: bits 0 to 4 the bound, bits 8 to 12 the segment mask"""
    b, value, segment = b & 31, c & 31, c >> 8 & 31; limit = lane & segment | value & ~segment
    j = {"idx": lane & segment | b & ~segment, "up": lane - b, "down": lane + b, "bfly": lane ^ b}[way]; good = j >= limit if way == "up" else j <= limit
    return (j if good else lane), int(good)
def groups(rng):
    """Scattered groups of a warp. In half of the cases some lanes do not call"""
    lanes = list(range(32)); style = rng.randrange(4)
    if style == 0: parts = [[i for i in lanes if i % 2 == k] for k in range(2)]
    elif style == 1: step = rng.choice([3, 4, 5]); parts = [[i for i in lanes if i % step == k] for k in range(step)]
    else: rng.shuffle(lanes); n = rng.choice([1, 2, 3]); some = lanes[:rng.choice([12, 20, 27, 31])] if n == 1 or style == 2 else lanes; parts = [some[k::n] for k in range(n)]
    if rng.random() < .3 and len(parts) > 1: parts = parts[1:]
    mask = [0] * 32
    for part in parts:
        for i in part: mask[i] = sum(1 << k for k in part)
    return mask
def make():
    """(way, mask, selectors, c, wrong c, words). Of many tries the ones in which every lane reads one that calls, and the most lanes clamp or move beyond the first segment"""
    rng, cases = random.Random(20261230), []
    for way in WAYS:
        kept = 0
        while kept < EACH:
            mask = groups(rng); calls = [i for i in range(32) if mask[i]]; segment = rng.choice([24, 24, 28, 16, 30, 8, rng.randrange(1, 31)]); rest = 31 & ~segment; best = None
            for _ in range(12):
                value = rng.choice([31, 31, 0, rng.randrange(32) & rest]) if way != "up" else rng.choice([0, 0, rng.randrange(32) & rest]); c = segment << 8 | value; b = [0] * 32
                same = rng.randrange(1, 32) if kept % 2 else None  # one selector for all, or one of its own for each lane
                for i in calls:
                    fine = [k for k in range(32) if mask[i] >> answer(way, i, k, c)[0] & 1]
                    b[i] = same if same is not None and same in fine else rng.choice(fine) if fine else None
                if None in [b[i] for i in calls]: continue
                got = {i: answer(way, i, b[i], c) for i in calls}; score = sum(i & segment and (not got[i][1]) for i in calls) + sum(got[i][0] != i for i in calls)
                if best is None or score > best[0]: best = score, c, b, got
            if not best or not best[0]: continue
            _, c, b, got = best; other = [s << 8 | c & 31 for s in range(32) if s != segment and all(mask[i] >> answer(way, i, b[i], s << 8 | c & 31)[0] & 1 for i in calls)]
            wrong = max(other, key=lambda x: sum(answer(way, i, b[i], x) != got[i] for i in calls), default=c)
            high = rng.getrandbits(32); word = [rng.getrandbits(27) << 5 | i for i in range(32)]  # the low bits name the lane. Bits of selector and bound that do not count are noise
            cases.append((way, mask, [x | (rng.getrandbits(32) & ~31) for x in b], c | high & ~0x1F1F, wrong | high & ~0x1F1F, word)); kept += 1
    return cases
def packed(cases): return b"".join(struct.pack("<100I", *word, *mask, *b, WAYS.index(way), c, wrong, 0) for way, mask, b, c, wrong, word in cases)
def expected(cases, wrong=False):
    out = []
    for way, mask, b, c, other, word in cases:
        for i in range(32): j, good = answer(way, i, b[i], other if wrong else c); out += [word[j], good, UNSET] if mask[i] else [UNSET] * 3
    return struct.pack(f"<{len(out)}I", *out)


if __name__ == "__main__": open(sys.argv[1], "wb").write(packed(make()))
