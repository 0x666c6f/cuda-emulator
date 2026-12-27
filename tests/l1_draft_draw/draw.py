"""Sampled drafts of the pinned L1 draft head and the records they leave (little-endian CPU)."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
from fractions import Fraction as Q
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import random
import resource
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from k14_weights.check import PIN, ROOT, oracle, require, run
from l1_mma_route.check import Case as Wide
from l1_route.check import CHEVRONS, SOURCES, Case as Screen

rn, bits, value = oracle.rn, oracle.bits, oracle.value
INF, NAN = math.inf, 0x7fc00031
NO_DRAFT, CONFIDENCE, NUMERIC_FAULT = 0xffffffff, 2, 4
GEN, DRAFT, KEEP, FLOOR = 28800, 4104, 512, value(bits(0.005, 32), 32)
FILLS, SEEDS = (0xff, 0x5a), (1, 2, 3)


def word(x):
    return x if isinstance(x, int) else bits(float(x), 32)


def number(w):
    return struct.unpack('<f', struct.pack('<I', w))[0]


# ---- the definition, in rationals: sampled_drafts.rs draft_dist, draw_draft, store_draft ----

def over(x, t):
    """x / t in binary32, x finite or infinite, t above 0. The sign of a zero makes no difference to a weight."""
    if abs(x) == INF:
        return x
    if t == INF:
        return Q(0)
    y = rn(Q(x) / Q(t), 24)
    return y if abs(y) < 2**128 else math.copysign(INF, y)


@lru_cache(None)
def weigh(x, t, top):
    """sampler::weight in binary64, or None where it is no number"""
    a = over(x, t)
    if abs(a) == INF or abs(top) == INF:
        return None if a == top else Q(0) if a < top else None
    return value(oracle.exp_bits(rn(a - top, 24)))


def u53(seed, position, stream=3):
    a, b, _, _ = oracle.philox(seed, position % 2**64, stream)
    return Q((a << 32 | b) >> 11, 2**53)


def greedy(cands):
    """argmax.cuh: the largest logit, ties to the lower head id; a NaN wins only from the first place."""
    first = cands[0]
    if math.isnan(first[1]):
        return first[0]
    return min((-x, i) for i, x in cands if not math.isnan(x))[1]


def distribution(cands, t, min_p, fault=''):
    """[(id, weight)] by logit, then id. cands: (id, logit), all finite unless a fault lets them in."""
    floor = min_p if min_p >= FLOOR else FLOOR
    if fault == 'floor':
        floor = INF if math.isnan(min_p) else min_p  # no weight is at least NaN
    top = over(max(x for _, x in cands), t)
    kept = [(i, x, weigh(x, t, top)) for i, x in cands]
    kept = [k for k in kept if k[2] is not None and (k[2] > floor if fault == 'strict' else k[2] >= floor)]
    kept.sort(key=lambda k: (-k[1], -k[0] if fault == 'ties' else k[0]))
    return [(i, rn(w, 24)) for i, _, w in kept]


def draw(dist, seed, position, fault=''):
    """Index of the token"""
    exact = sum(w for _, w in dist)
    require(rn(exact) == exact, 'a sum of at most 512 weights of at least 0.005 is exact in binary64')
    u = rn(u53(seed, position + (fault != 'position') - 1, 2 if fault == 'stream' else 3) * exact)
    cum = Q(0)
    for i, (_, w) in enumerate(dist):
        cum = rn(cum + w, 24 if fault == 'single' else 53)
        if u < cum or fault == 'at-most' and u == cum:
            return i
    return len(dist) - 1


class Head(Wide):
    """A head of tests/l1_mma_route with its INT4 scales divided by 64: logits a sampler can choose between, and still
    exact in binary32 in any order. One row of activations may be NaN and one zero, as in the consumer's row."""

    def __init__(self, *shape, nan_row=None, zero_row=None):
        super().__init__(*shape)
        self.nan_row = nan_row
        if zero_row is not None:
            self.x[zero_row] = [0] * self.d

    @lru_cache(None)
    def inputs(self):
        """tests/l1_route's header, then what tests/l1_mma_route packs"""
        packed = copy.copy(self)  # runs share this head
        packed.scale = [[s / 64 for s in row] for row in self.scale]
        packed.x = [[math.nan] * self.d if m == self.nan_row else row for m, row in enumerate(self.x)]
        return struct.pack('<3If3I', self.v, self.d, self.cap, self.margin, 0, 0, 0) + Wide.inputs(packed)[32:]

    def exact(self, m, i):
        return super().exact(m, i) / 64

    @lru_cache(None)
    def solve(self, m):
        return ([], [], []) if m == self.nan_row else super().solve(m)

    def unzeroed(self, m, i):
        """exact() of a rescore that forgets the zero points"""
        return sum(s * sum(w * a for w, a in zip(self.int4[i][32 * g:32 * g + 32], self.x[m][32 * g:32 * g + 32]))
                   for g, s in enumerate(self.scale[i])) / 2**14


class Row:
    """An entry: its candidates (head id, logit or its bits), and what its control block asks for."""

    def __init__(self, cands, t=1., min_p=0.005, seed=1, position=1000, gen=0, records=True, confidence=False):
        self.cands = [(i, word(x)) for i, x in cands]
        self.t, self.min_p, self.seed, self.position = word(t), word(min_p), seed, position
        self.gen, self.records, self.confidence = gen, records, confidence

    def window(self, fill):
        w = bytearray([fill]) * 512
        struct.pack_into('<QQ', w, 0, self.seed, self.position)
        struct.pack_into('<I', w, 96, self.min_p)
        struct.pack_into('<I', w, 188, (0xfffffffd & fill * 0x01010101) | (CONFIDENCE if self.confidence else 0))
        struct.pack_into('<QII', w, 240, int(self.records), self.t, self.gen)
        return w


class Call:
    """Consecutive drafts of one window per row, and the image after each: windows, fault blocks, records."""

    def __init__(self, name, rows, shortlist=None, first=1, drafts=1, faults=False, cap=None, screen=None, unzeroed=None):
        self.name, self.rows, self.shortlist, self.first, self.drafts = name, rows, shortlist, first, drafts
        self.faults, self.screen, self.unzeroed = faults, screen, unzeroed
        self.cap = cap or max(1, *(len(r.cands) for r in rows))

    def payload(self, fill):
        n, rows, cap = len(self.rows), self.rows, self.cap
        guard = bytes([fill]) * 512
        out = struct.pack('<6I', n, cap, self.drafts, self.first, len(self.shortlist or []), 2 if self.screen else int(self.faults))
        out += guard + b''.join(r.window(fill) for r in rows) + guard
        if self.screen:
            return out + self.screen.inputs()
        # Behind the last candidate: an id no shortlist has, and a NaN.
        ids = [w for r in rows for w in [i for i, _ in r.cands] + [NO_DRAFT] * (cap - len(r.cands))]
        logits = [w for r in rows for w in [x for _, x in r.cands] + [NAN] * (cap - len(r.cands))]
        words = [len(r.cands) for r in rows] + ids + logits + (self.shortlist or [])
        return out + struct.pack(f'<{len(words)}I', *words)

    def pick(self, row, j, fault):
        """(token, distribution, how, exact confidence or None)"""
        if not row.cands:
            return NO_DRAFT, [], 'none', Q(0)
        through = self.shortlist.__getitem__ if self.shortlist else lambda i: i
        cands = [(i, number(x)) for i, x in row.cands]
        token, t, min_p = through(greedy(cands)), number(row.t), number(row.min_p)
        sound = all(math.isfinite(x) for _, x in cands)
        # expf is the host's. Only equal logits, 1 / n, and no answer at all have a value here.
        sure = Q(0) if not sound else rn(Q(1, len(cands)), 24) if len({x for _, x in cands}) == 1 else None
        if not (row.records and t > 0) or fault == 'dispatch':
            return token, [], 'plain', sure
        if not sound and fault != 'unsound':
            return token, [], 'unsound', sure
        dist = distribution([(i if fault == 'unmapped' else through(i), x) for i, x in cands], t, min_p, fault)
        if not dist:
            return token, [], 'empty', sure
        at = draw(dist, row.seed, row.position + 1 + j, fault)
        return dist[at][0], dist, 'best' if at == 0 else 'other', sure

    def launches(self, fault):
        """The launcher's kernels in order: screen, selection, INT4 rescore or tensor core rescore, draw or pick"""
        if not self.screen:
            return bytes(4)
        return b'SC' + (b'M' if self.screen.d // 32 % 16 else b'U') + (b'P' if fault == 'dispatch' else b'D')

    def images(self, fill, fault=''):
        """(image of every launch, offsets of confidences without a value here, outcome of every row)"""
        rows = self.unzeroed if fault == 'unzeroed' else self.rows
        n, how, unsure = len(rows), [], []
        windows = [r.window(fill) for r in rows]
        flags = [bytearray(512) for _ in rows]
        records = bytearray([fill]) * ((n + 1) * 2 * GEN)
        out = bytearray()
        for j in range(self.first - 1, self.first - 1 + self.drafts):
            for m, (row, w) in enumerate(zip(rows, windows)):
                token, dist, outcome, sure = self.pick(row, j, fault)
                how.append(outcome)
                struct.pack_into('<I', w, 28 + 4 * j, token)
                if row.confidence:
                    at = 484 + 4 * j
                    struct.pack_into('<I', w, at, bits(float(sure or 0), 32))
                    if sure is None:
                        unsure.append(len(out) + 512 * (m + 1) + at)
                if self.faults and any(not math.isfinite(number(x)) for _, x in row.cands) or self.faults and not row.cands:
                    struct.pack_into('<I', flags[m], 332, NUMERIC_FAULT)
                if not (row.records and number(row.t) > 0) or fault == 'dispatch':
                    continue
                gen = struct.unpack_from('<I', w, 252)[0]
                into = (gen ^ (j == 0 and fault != 'overwrite')) & 1
                at = (2 * m + 1 + into) * GEN
                if j == 0:
                    struct.pack_into('<QQ', records, at, row.position, 0)
                    for later in range(1, 7) if fault != 'later' else ():
                        struct.pack_into('<I', records, at + 16 + later * DRAFT + 4, 0)
                    if fault != 'flip' or not row.cands:
                        struct.pack_into('<I', w, 252, (gen ^ 1) & 1)
                at += 16 + j * DRAFT
                struct.pack_into('<II', records, at, 0 if fault == 'unnamed' and not row.cands else token, len(dist))
                for i, (token, weight) in enumerate(dist):
                    struct.pack_into('<I', records, at + 8 + 4 * i, token)
                    struct.pack_into('<I', records, at + 8 + 4 * KEEP + 4 * i, bits(float(weight), 32))
            guard = bytes([fill]) * 512
            out += guard + b''.join(windows) + guard + b''.join(flags) + records + self.launches(fault)
        return bytes(out), unsure, how


# ---- the cases ----

def near(target):
    """The float x with exp64(x), rounded to binary32, equal to target, or None"""
    w = bits(math.log(target), 32)
    return next((x for x in (value(w + d, 32) for d in (0, 1, -1, 2, -2)) if rn(value(oracle.exp_bits(x)), 24) == target), None)


@lru_cache(None)
def thresholds():
    """{-1, 0, 1: logits and seed} that put the variate one unit under a prefix sum, on it and one unit over it.

    Weights in [1/8, 1/4) are multiples of 2^-26. A continued fraction of the variate finds totals m / 2^26 whose
    product with it is that close to a multiple of 2^-26."""
    unit, found = 2**26, {}
    for seed in range(1, 4000):
        u = u53(seed, 1001)
        rng, x, steps = random.Random(seed), u, [(0, 1), (1, 0)]  # of 1 / u: a first member is a denominator of u's
        while x and steps[-1][0] < 2**29:
            x = 1 / x
            whole = math.floor(x)
            steps.append(tuple(whole * b + a for a, b in zip(*steps[-2:])))
            x -= whole
        near_misses = [q for q, _ in steps if 2**20 < q < 2**29]
        for m in sorted({a * p + b * q for p in near_misses for q in near_misses for a in range(1, 9) for b in range(-8, 9)}):
            if not 2 * unit <= m <= 6 * unit:
                continue
            prefix = round(u * m)
            product = rn(u * Q(m, unit))
            ulp = Q(2)**(math.floor(math.log2(prefix / unit)) - 52) if prefix > unit else Q(1)
            gap = (product - Q(prefix, unit)) / ulp
            if gap not in (-1, 0, 1) or gap in found:
                continue
            large, small = prefix - unit, m - prefix
            sizes = [next((n for n in range(2, 32) if lo < Q(part, n * unit) < hi), None)
                     for part, lo, hi in ((large, .2, .235), (small, .135, .18))]
            if None in sizes:
                continue
            logits = [Q(0)]
            for part, n in zip((large, small), sizes):
                for _ in range(200):
                    some = [near(Q(part // n + rng.randrange(-unit // 200, unit // 200), unit)) for _ in range(n - 1)]
                    if None in some:
                        continue
                    last = near(Q(part, unit) - sum(rn(value(oracle.exp_bits(x)), 24) for x in some))
                    if last is not None:
                        logits += some + [last]
                        break
            if len(logits) == 1 + sum(sizes):
                found[int(gap)] = ([float(x) for x in logits], seed, sizes[0])
        if len(found) == 3:
            return found
    raise SystemExit('no thresholds')


def straddle():
    """Two adjacent logits: exp64 of the first is at least the floor of min_p, of the second it is not."""
    w = bits(math.log(0.005), 32)
    kept = [value(oracle.exp_bits(value(w + d, 32))) >= FLOOR for d in range(-4, 5)]
    require(kept == sorted(kept, reverse=True) and True in kept and False in kept, 'the floor of min_p')
    return number(w - 4 + kept.index(False) - 1), number(w - 4 + kept.index(False))


def calls():
    rng = random.Random(0x11d4af)

    def some(n, spread=6., step=0):
        ids = sorted(rng.sample(range(2 * n + 1), n))
        xs = [(rng.random() - .5) * spread for _ in ids]
        return [(i, round(x / step) * step if step else x) for i, x in zip(ids, xs)]

    back = [9000 - 7 * i for i in range(1100)]  # a shortlist that turns ties around
    key = 0x9e3779b97f4a7c15
    # The entries of the consumer's row: the first asks for the confidence, the second begins in generation 1, the last has no
    # records. Its temperatures and floors.
    for i, (n, t, min_p) in enumerate([(64, .8, .005), (300, 1., .005), (512, .48, .02), (64, .8, .005), (8, .25, .3), (64, .8, 1.)]):
        rows = [Row(some(max(1, n - e)), t, min_p, key ^ (41 + i + e), 1000 + 77 * e, int(e == 1), e < 3, e == 0) for e in range(4)]
        yield Call(f'row/{i}', rows, None if i == 3 else [1000 + 3 * k for k in range(1100)], drafts=3)
    ties = [(i, x) for i, x in enumerate([1., 3., 2., 3., -0., 2., 0., 3., 0.])]
    yield Call('ties', [Row(ties, 1.5, seed=s) for s in range(1, 9)], back)
    yield Call('ties/plain ids', [Row(ties, 1.5, seed=s) for s in range(1, 9)])
    yield Call('zeros', [Row([(2, -0.), (3, 0.), (5, -0.)], seed=s, confidence=True) for s in range(1, 5)], back)
    # min_p on a weight, one float under it and one over it, and its floor.
    one, less = [(1, 0.), (4, 0.), (6, -2.**-24), (7, -2.**-23)], number(0x3f7fffff)
    yield Call('min_p/one', [Row(one, 1., p, seed=3) for p in (1., less, number(0x3f800001), INF)], back)
    inside, outside = straddle()
    yield Call('min_p/floor', [Row([(0, outside), (1, 0.), (2, inside), (3, outside), (4, -6.)], 1., p, seed=5)
                               for p in (0., -1., NAN, .004, .005, number(word(.005) + 1), -0., -INF)])
    for gap, name in ((-1, 'under'), (0, 'on'), (1, 'over')):
        logits, seed, _ = thresholds()[gap]
        ids = list(range(len(logits)))
        random.Random(gap).shuffle(ids)
        yield Call(f'prefix/{name}', [Row(sorted(zip(ids, logits)), 1., seed=seed)])
    for n in (1, 2, 127, 128, 129, 511, 512):
        yield Call(f'size/{n}', [Row([(i, 1.25) for i in range(n)], .7, seed=n, confidence=True), Row(some(n, 4.), .9, seed=n)], back, cap=512)
    for i, bad in enumerate((NAN, INF, -INF, 0xffc00001)):
        rows = [Row([(k, bad if k == at else x) for k, x in enumerate([.5, 2., 1., 2., .75])], seed=7 + i, gen=i & 1, confidence=True)
                for at in (0, 1, 4)]
        yield Call(f'no number/{bad:x}' if isinstance(bad, int) else f'no number/{bad}', rows, back, drafts=2, faults=bool(i & 1))
    yield Call('no number/all', [Row([(3, NAN), (4, NAN)]), Row([(3, -INF), (4, -INF)], confidence=True), Row([(3, INF), (4, INF)])], faults=True)
    yield Call('none', [Row([], gen=1, confidence=True), Row([(5, 1.)]), Row([], records=False), Row([], t=0.)], drafts=2, faults=True)
    yield Call('none/no fault block', [Row([]), Row([], gen=1)], first=2, drafts=2)
    # A quotient past binary32: nothing has a weight, or only the best has.
    yield Call('overflow', [Row([(0, 1e30), (1, 2e30)], 1e-20), Row([(0, -1e30), (1, -2e30)], 1e-20), Row([(0, 0.), (1, -1e30)], 1e-20),
                            Row([(0, 1.), (1, 0.)], number(1))])
    off = some(12)
    yield Call('temperature', [Row(off, t, seed=11, gen=3) for t in (0., -0., -1., NAN, number(1), .1, 100., INF)], back)
    # What an entry without records has: k_pick's token, and its generation as it was.
    yield Call('no records', [Row(off, 1., seed=s, gen=s, records=False, confidence=s == 2) for s in range(4)], back, drafts=2)
    yield Call('generation', [Row(some(9), 2., seed=20 + g, gen=g) for g in (0, 1, 2, 3, 0xfffffffe, NO_DRAFT)], drafts=7)
    yield Call('late', [Row(some(9), 2., seed=30 + g, gen=g) for g in range(4)], first=5, drafts=3)
    yield Call('position', [Row(some(40), 2., seed=key, position=p) for p in (2**32 - 3, 2**32 - 1, 2**56 + 5, 2**64 - 3)], drafts=4)
    for i in range(12):
        rows = [Row(some(rng.randrange(1, 90), 8., .25 if i & 1 else 0), rng.choice((.3, .6, 1., 1.7)), rng.choice((.005, .05, .3)),
                    rng.getrandbits(64), rng.getrandbits(40), rng.getrandbits(1)) for _ in range(4)]
        yield Call(f'seeded/{i}', rows, back if i & 2 else None, drafts=2)
    # The launcher: screen, selection, rescore and draw. Its candidates and their integer logits: tests/l1_route.
    for name, screen, t in (('screen', Screen(11, 32, 400.), 40.), ('screen/cap', Screen(12, 5, 400.), 60.),
                            ('screen/ties', Screen(13, 32, 90., same=(5, 17, 21, 30)), 30.), ('screen/no number', Screen(14, 16, 200., nan_row=1), 40.)):
        rows = []
        for m in range(2):
            _, chosen, exact = screen.solve(m)
            rows.append(Row([(i, float(x)) for i, x in zip(chosen, exact)], t, seed=key ^ m, position=1000 + 77 * m, gen=m,
                            records=name != 'screen/cap' or m == 0, confidence=m == 0))
        yield Call(name, rows, screen.shortlist, drafts=3, cap=screen.cap, screen=screen)
    # The consumer's row: its seven shapes, caps, temperatures, floors, seeds and entries. The heads, and margins eight times
    # the row's, are the fixture's.
    for v, d, rows, cap, margin, seed, t, min_p, *odd in SHAPES:
        head = Head(seed, v, d, rows, cap, 8 * margin, **dict(*odd))
        solved = [head.solve(m)[1:] for m in range(rows)]
        entries = [[Row(list(zip(ids, xs)), t, min_p, key ^ (seed + e), 1000 + 77 * e, int(e == 1), e + 1 < rows or rows == 1, e == 0)
                    for e, (ids, xs) in enumerate(lists)]
                   for lists in (solved, [(ids, [head.unzeroed(m, i) for i in ids]) for m, (ids, _) in enumerate(solved)])]
        yield Call(f'shape/{v}x{d}/{rows}', entries[0], None if d == 576 else head.shortlist, drafts=3, cap=cap, screen=head, unzeroed=entries[1])


SHAPES = [(1024, 1024, 4, 64, 2., 41, .8, .005), (2048, 512, 2, 512, 3., 42, 1., .005), (2048, 512, 3, 512, 3., 43, .48, .02),
          (1024, 576, 4, 64, 2., 44, .8, .005), (512, 512, 2, 8, 100., 45, .25, .3),
          (256, 512, 4, 16, 2., 46, .8, .005, {'nan_row': 1, 'zero_row': 2}), (512, 1024, 1, 64, 2., 47, .8, 1.)]
CENSUS = {'other': 198, 'best': 132, 'empty': 6, 'unsound': 27, 'plain': 51, 'none': 16}
L1, RESCORE = 'kernels/l1_draft_screen.cu', 'kernels/head_rescore.cuh'
FAULTS = [  # case, source text, edit, oracle fault
    ('min_p/one', '>= (double)min_p)) continue;', '> (double)min_p)) continue;', 'strict'),
    ('min_p/floor', 'fmaxf(window->min_p, 0.005f)', 'window->min_p', 'floor'),
    ('prefix/on', 'if (u < cum) {', 'if (u <= cum) {', 'at-most'),
    ('prefix/on', 'cum = __dadd_rn(cum, (double)sw[i]);', 'cum = (double)(float)__dadd_rn(cum, (double)sw[i]);', 'single'),
    ('row/0', 'position, SPK_STREAM_DRAFT)', 'position, SPK_STREAM_RESIDUAL)', 'stream'),
    ('position', 'position = window->position + p.draft_index;', 'position = window->position + j;', 'position'),
    ('ties', '(ido < idi ||', '(ido > idi ||', 'ties'),
    ('ties', 'kid[slot] = p.shortlist ? p.shortlist[ids[i]] : ids[i];', 'kid[slot] = ids[i];', 'unmapped'),
    (f'no number/{-INF}', 'if (rec && !invalid) {', 'if (rec) {', 'unsound'),
    ('generation', '(window->draft_gen ^ (j == 0u ? 1u : 0u)) & 1u', 'window->draft_gen & 1u', 'overwrite'),
    ('generation', 'rec->n = kept;\n      if (j == 0u) window->draft_gen = (window->draft_gen ^ 1u) & 1u;', 'rec->n = kept;', 'flip'),
    ('row/1', 'g->drafts[later].n = 0u;', '(void)0;', 'later'),
    ('screen', 'if ((a->ops & SPK_HEAD_DRAW) && a->draft_index) {', 'if (false) {', 'dispatch'),
    ('shape/1024x576/4', 'const float sxm = sx[g];', 'const float sxm = 0.0f * sx[g];', 'unzeroed'),
    ('shape/1024x1024/4', '& 15u) - zp;', '& 15u) - 0 * zp;', 'unzeroed'),
    ('shape/256x512/4', 'rec->token = SPK_NO_DRAFT;', 'rec->token = 0u;', 'unnamed'),
]


def check(args, tmp):
    require(sys.byteorder == 'little', 'requires little-endian host')
    source = {}
    for name, digest in SOURCES.items():
        raw = subprocess.check_output(['git', '--no-replace-objects', '-C', args.sparkplug, 'show', f'{PIN}:crates/sparkplug-cuda/{name}'])
        require(hashlib.sha256(raw).hexdigest() == digest, f'pin mismatch {name}')
        source[name] = raw.decode()
    # g++ has no <<<...>>>. l1_route's six rewrites, and nothing else of the consumer, in every copy.
    for file, old, new in CHEVRONS:
        require(source[f'kernels/{file}'].count(old) == 1, 'launch site drift')
        source[f'kernels/{file}'] = source[f'kernels/{file}'].replace(old, new)
    require('>>>(' not in source[L1] + source[RESCORE], 'another launch site')
    adapter, core = ROOT / 'adapters/sparkplug', ROOT / 'emu'
    flags = [args.compiler, '-std=c++17', args.optimize, '-fno-fast-math', '-ffp-contract=off', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE',
             '-I', adapter, '-I', core, '-I', core / 'include']
    if 'clang' not in args.compiler:
        flags.append('-fno-extern-tls-init')
    if args.sanitize:
        flags.extend(['-fsanitize=undefined', '-fno-sanitize-recover=all'])

    def unpack(at, edit=None):
        """A private copy of the pinned files for each build, so builds can overlap."""
        require(not edit or source[L1].count(edit[0]) + source[RESCORE].count(edit[0]) == 1, f'mutation site drift: {edit}')
        for file, text in source.items():
            if edit and file in (L1, RESCORE):
                text = text.replace(*edit)
            (at / file).parent.mkdir(parents=True, exist_ok=True)
            (at / file).write_text(text)
        return [x for d in ('kernels', 'include', 'shim') for x in ('-I', at / d)]

    def build(name, edit=None):
        at = tmp / name
        run(*flags, *unpack(at, edit), HERE / 'probe.cpp', *objects, '-Wl,--no-undefined', '-o', at / 'probe')
        return at / 'probe'

    def compare(exe, chosen, seed, fill, fault=''):
        """Every byte of every launch. A confidence without a value here has to be a probability."""
        p = subprocess.run([exe, str(seed), str(fill)], input=struct.pack('<I', len(chosen)) + b''.join(c.payload(fill) for c in chosen),
                           capture_output=True, timeout=300)
        require(not p.returncode and not p.stderr, f'{exe}: {p.returncode} {p.stderr.decode()}')
        at = 0
        for c in chosen:
            want, unsure, _ = images(c, fill, fault)
            got, at = bytearray(p.stdout[at:at + len(want)]), at + len(want)
            require(len(got) == len(want), f'{c.name}: short output')
            for launch in range(c.drafts):
                size = len(want) // c.drafts
                for o in (o for o in unsure if o < (launch + 1) * size):  # it stays in the window's later images
                    o = o % size + launch * size
                    require(0 < struct.unpack_from('<f', got, o)[0] <= 1, f'{c.name}: confidence at {o}')
                    got[o:o + 4] = want[o:o + 4]
            if got != want:
                o = next(i for i, (x, y) in enumerate(zip(got, want)) if x != y)
                raise SystemExit(f'{c.name} seed {seed} fill {fill:x} {fault}: byte {o}: got {got[o]}, expected {want[o]}')
        require(at == len(p.stdout), 'long output')

    @lru_cache(None)
    def images(c, fill, fault=''):
        return c.images(fill, fault)

    with ThreadPoolExecutor(args.jobs) as pool:
        includes = unpack(tmp / 'core')
        parts = [core / 'api.cpp', core / 'cuda_emu.cpp', adapter / 'runtime.cpp']
        objects = [tmp / (src.stem + '.o') for src in parts]
        list(pool.map(lambda src, obj: run(*flags, *includes, '-c', src, '-o', obj), parts, objects))
        plain = pool.submit(build, 'plain')
        wrong = [(f, pool.submit(build, f'{i}-{f[3]}', f[1:3])) for i, f in enumerate(FAULTS)] if args.mutate else []
        cases = {c.name: c for c in calls()}
        for c in cases.values():  # pack every head once, before runs overlap
            c.payload(FILLS[0])
        census = Counter(h for c in cases.values() for h in images(c, FILLS[0])[2])
        for name, gap in (('under', -1), ('on', 0), ('over', 1)):
            dist = cases[f'prefix/{name}'].pick(cases[f'prefix/{name}'].rows[0], 0, '')[1]
            _, seed, last = thresholds()[gap]
            total, prefix = sum(w for _, w in dist), sum(w for _, w in dist[:last + 1])
            u = rn(u53(seed, 1001) * total)
            require((u > prefix) - (u < prefix) == gap, f'prefix/{name} is not {name}')
            print(f'prefix/{name}: variate {bits(float(u)):016x}, prefix {bits(float(prefix)):016x}, {len(dist)} weights, total {float(total)}')
        print(f'{len(cases)} calls, {sum(c.drafts for c in cases.values())} launches, {sum(census.values())} drafts', dict(census))
        require(census == CENSUS and len(cases) == 57, 'case drift')
        exe = plain.result()
        # The large heads run on their own, so runs can overlap.
        shares = [[c for c in cases.values() if not c.name.startswith('shape/')]] + [[c] for c in cases.values() if c.name.startswith('shape/')]
        list(pool.map(lambda way: compare(exe, *way), [(share, s, f) for share in shares for s in SEEDS for f in FILLS]))
        print(f'PASS {len(SOURCES)} pins, {len(SEEDS)} schedules, {len(FILLS)} fills, every byte')
        for (name, _, _, fault), exe in wrong:
            c = cases[name]
            require(images(c, FILLS[0], fault)[0] != images(c, FILLS[0])[0], f'inert {fault}')
            compare(exe.result(), [c], SEEDS[0], FILLS[0], fault)
            print(f'caught {fault} ({name}): exactly the wrong image predicted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sparkplug', type=Path)
    parser.add_argument('--mutate', action='store_true')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--compiler', default='g++')
    parser.add_argument('--optimize', default='-O2', choices=('-O0', '-O2', '-O3'))
    parser.add_argument('--jobs', type=int, default=4)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as work:
        check(parser.parse_args(), Path(work))
