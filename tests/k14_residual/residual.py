"""Weighted draws of the pinned K14 behind sampled drafts, and their commit (little-endian CPU)."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as Q
import hashlib
from pathlib import Path
import random
import resource
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from k14_weights.check import FILES, GATES, PIN, ROOT, oracle, require, run
from k14_truncate.walk import walk
from k14_verify.verify import case as chain

rn, bits, value = oracle.rn, oracle.bits, oracle.value
SAMPLE, VERIFY, COUPLED = 1, 2, 4
NAN, UNUSED = 0x7fc00031, 0xabababab
RESULT = 512 + 40


def f32(x):
    return value(bits(float(x), 32), 32)


def total(xs):
    z = Q(0)
    for x in xs:
        z = rn(z + x)
    return z


def u53(seed, pos, stream):
    a, b, _, _ = oracle.philox(seed, pos, stream)
    return Q((a << 32 | b) >> 11, 1 << 53)


def rank(row, t, min_p):
    """sampler.rs kept_candidates: what min_p keeps, best logit first, then the lower ID."""
    row = sorted(row, key=lambda x: (-x[1], x[0]))
    top = rn(row[0][1] / t, 24)
    weighed = [(i, value(oracle.exp_bits(rn(rn(x / t, 24) - top, 24)))) for i, x in row]
    return [(i, w) for i, w in weighed if w >= min_p]


def coupled(ranked, k, p, seed, pos, draft, record, fault, edges):
    """sampled_drafts.rs coupled_draw in rationals: token and branch. `edges` gets each test."""
    kept, z, plain = walk(ranked, k, p, seed, pos)
    mass, q = total(w for _, w in record), {}
    for i, w in record:
        if i not in q or fault == 'last-entry':
            q[i] = rn(w / mass) if mass > 0 and w >= 0 else Q(0)
    if q.get(draft, 0) <= 0:
        return plain, 'no-share'
    target = [(i, rn(w / value(z))) for i, w in ranked[:kept]]
    have = dict(target).get(draft, Q(0))
    if have >= q[draft]:
        return draft, 'certain'
    u, ratio = u53(seed, pos, 1), rn(have / q[draft])
    edges['accept'] = u, [ratio]
    if u < ratio or (fault == 'accept-tie' and u == ratio):
        return draft, 'accepted'
    rest = [(i, x if fault == 'no-subtract' else rn(x - q.get(i, 0))) for i, x in target]
    if fault != 'no-clip':
        rest = [(i, max(x, Q(0))) for i, x in rest]
    left = total(x for _, x in rest)
    if left <= 0:
        return (draft if have or fault == 'fallback' else ranked[0][0]), 'empty'
    ids, steps = [], []
    for i, x in rest:
        if x > 0:
            steps.append(rn((steps[-1] if steps else 0) + rn(x / left)))
            ids.append(i)
    u = u53(seed, pos, 2)
    edges['residual'] = u, steps
    at = (bisect_left if fault == 'residual-tie' else bisect_right)(steps, u)
    return ids[min(at, len(ids)-1)], 'residual' if have else 'residual, draft cut'


def generation(pos, drafts):
    """The bytes sampled_drafts.rs documents. Every unused word is a NaN."""
    raw = bytearray(struct.pack('<I', NAN) * 7200)
    struct.pack_into('<Q', raw, 0, pos)
    for j in range(7):
        token, record, *n = drafts[j] if j < len(drafts) else (NAN, [])
        at = 16 + 4104*j
        struct.pack_into('<II', raw, at, token, *(n or [len(record)]))
        for i, (name, w) in enumerate(record):
            struct.pack_into('<I', raw, at + 8 + 4*i, name)
            struct.pack_into('<I', raw, at + 2056 + 4*i, bits(float(w), 32))
    return bytes(raw)


class Launch:
    """One call. `gens` is empty or two generations: (position, [(token, record[, n])])."""

    def __init__(self, name, rows, *, seed=0, pos=0, t=1., min_p=0.005, k=0, p=1., ops=SAMPLE | COUPLED,
                 gens=(), gen=0, td=0.75, window=None, drafts=None, stops=(), flags=0, screened=True):
        self.name, self.seed, self.pos, self.k, self.ops, self.gen = name, seed, pos, k, ops, gen
        self.stops, self.flags, self.screened = stops, flags, screened
        self.t, self.min_p, self.p, self.td = map(f32, (t, min_p, p, td))
        self.rows = [[(i, f32(x)) for i, x in row] for row in rows]
        self.gens = [(at, [(d[0], [(i, f32(w)) for i, w in d[1]], *d[2:]) for d in ds]) for at, ds in gens]
        if window is None:
            window = [d[0] for d in self.gens[gen & 1][1]][:len(rows)-1] if gens else []
        self.window = window
        self.drafts = len(window) if drafts is None else drafts

    def vouched(self, r, fault):
        """sampled_drafts.rs Records::vouched for row r, or None."""
        routed = self.ops & COUPLED and self.screened or fault == 'route'
        if not (self.gens and routed and (self.td > 0 or fault == 'cold')):
            return None
        at, ds = self.gens[0 if fault == 'generation' else self.gen & 1]
        if (at != self.pos and fault != 'stale') or (r >= self.drafts and fault != 'count'):
            return None
        same = [d[0] == w for d, w in zip(ds, self.window)][:r+1]
        if len(same) <= r or not (same[r] if fault == 'prefix' else all(same)):
            return None
        if fault == 'gap' and not all(d[1] for d in ds[:r]):
            return None
        return ds[r][:2] if ds[r][1] else None

    def tokens(self, fault=''):
        out, self.branches, self.edges, self.raised = [], [], [], 0
        drawn = 0 < self.t <= 1 and f32(0.005) <= self.min_p <= 1
        for r, row in enumerate(self.rows):
            ranked, edges = rank(row, self.t, self.min_p) if drawn else [], {}
            self.raised |= (0 if drawn else 4) | (len(ranked) > 2048)
            pos, rec = (self.pos + r + 1) % 2**64, self.vouched(r, fault)
            if not drawn or len(ranked) > 2048:
                got = min((-x, i) for i, x in row)[1], 'greedy'
            elif rec:
                got = coupled(ranked, self.k, self.p, self.seed, pos, *rec, fault, edges)
            else:
                got = walk(ranked, self.k, self.p, self.seed, pos)[2], 'plain'
            out.append(got[0])
            self.branches.append(got[1])
            self.edges.append(edges)
        return out

    def images(self, fault=''):
        """The call, then its expected control block and tokens. k14_verify states the chain rule."""
        tokens = self.tokens(fault)
        head = (self.flags if self.screened else self.flags & ~1) | self.raised
        _, wire, after = chain(self.name, tokens, self.window, self.stops, pos=self.pos, flags=head, k=self.drafts)
        before = bytearray(wire[16:528])
        for ctl in (before, after):
            struct.pack_into('<Q', ctl, 0, self.seed)
            struct.pack_into('<fffI', ctl, 88, self.t, self.p, self.min_p, self.k)
            struct.pack_into('<fI', ctl, 248, self.td, self.gen)
            struct.pack_into('<8I', ctl, 344, *map(len, self.rows), *[0]*(8-len(self.rows)))
        expected = bytes(after[:512] if self.ops & VERIFY else before)
        struct.pack_into('<I', before, 332, self.flags)
        width = max(map(len, self.rows)) + self.screened  # a NaN behind the last candidate
        cells = [row + [(NAN, None)]*(width-len(row)) for row in self.rows]
        words = [NAN if x is None else bits(float(x), 32) for row in cells for _, x in row]
        words += [i for row in cells for i, _ in row] if self.screened else []
        payload = (struct.pack('<6I', self.ops, len(self.rows), 4, width, self.screened, bool(self.gens)) + before +
                   struct.pack('<10I', 71, *[UNUSED]*8, 73) + struct.pack(f'<{len(words)}I', *words) +
                   b''.join(generation(*g) for g in self.gens))
        return payload, expected + struct.pack('<10I', 71, *tokens, *[UNUSED]*(8-len(tokens)), 73)


def exponent(x):
    e = x.numerator.bit_length() - x.denominator.bit_length()
    return e if x >= Q(2)**e else e - 1


def split(x):
    """FP32 terms that add up to x exactly, front to back."""
    terms = []
    while x:
        step = Q(2)**(exponent(x) - 20)
        terms.append(x // step * step)
        x -= terms[-1]
    return terms


def boundary(kind):
    """A 53-bit variate that equals its threshold, and a threshold just above the same variate."""
    residual = kind == 'residual'
    row = [(9, 0), (2, 0), (5, 0)] if residual else [(5, 0), (2, 0)]
    third = rn(Q(1, 3))
    for seed in range(1000):
        u = u53(seed, 1, 2 if residual else 1)
        if not (Q(1, 16) < u < Q(7, 16) if residual else Q(9, 16) < u):
            continue
        # The record's sum sets the share of the entry of weight 1, and so the threshold.
        aim, found = rn(1 / (third - third*u/(1-u)) if residual else 2*u), {}
        for delta in range(-8, 9):
            first, *others = split(aim + delta * Q(2)**(exponent(aim)-52) - 1)
            record = [(2, first), (5, 1)] if residual else [(2, 1), (7, first)]
            record += [(100+i, w) for i, w in enumerate(others)]
            c = Launch(kind, [row, row], seed=seed, gens=[(0, [(2, record)]), (9, [])])
            c.tokens()
            at, steps = c.edges[0].get(kind, (0, []))
            if len(steps) == 1 + residual and 0 <= steps[0]-at <= Q(1, 2**50):
                c.name += '/above' if steps[0] > at else '/tie'
                found.setdefault(c.name, c)
        if len(found) == 2:
            return list(found.values())
    raise SystemExit(f'no {kind} boundary')


def seek(name, fault, *args, **kw):
    """The first seed at which the named fault would show."""
    for seed in range(200):
        c = Launch(name, *args, seed=seed, **kw)
        if c.tokens() != c.tokens(fault):
            return c
    raise SystemExit(f'{name} never shows {fault}')


def vectors():
    yield from boundary('accept')
    yield from boundary('residual')
    three, two = [(9, 0), (2, 0), (5, 0)], [(5, 0), (2, 0)]
    none = (77, [])
    # q(5) exceeds p(5), so its residual is negative before the clip.
    yield seek('clip', 'no-clip', [three, two], gens=[(0, [(2, [(2, 1), (5, 0.875), (9, 0.125)])]), none])
    yield seek('subtract', 'no-subtract', [three, two], gens=[(0, [(2, [(2, 1), (5, 0.5)])]), none])
    # A share too small to move the sum. Rejection is certain and p - q is zero everywhere.
    yield seek('empty/outside', 'fallback', [two, two], gens=[(0, [(99, [(2, 1), (5, 1), (99, 2**-60)])]), none])
    # A negative weight, which no draft head writes, is the only short way to the other fallback.
    yield next(c for s in range(99) for c in [Launch('empty/inside', [two, two], seed=s, gens=[
        (0, [(5, [(2, 1), (5, 1), (77, -1)])]), none])] if c.tokens() and c.branches[0] == 'empty')
    yield seek('duplicate', 'last-entry', [three, two], gens=[(0, [(2, [(5, 1), (2, 0.25), (2, 2)])]), none])
    yield Launch('absent', [three, two], gens=[(0, [(2, [(5, 1), (9, 0.5)])]), none])

    # Which rows the records speak for. The other generation always gives another answer.
    rows = [three, two, three, two]
    good = [(2, [(2, 1), (5, 0.25)]), (5, [(5, 1)]), (9, [(9, 1), (2, 0.5)])]
    other = [(2, [(9, 1), (2, 0.125)]), (5, [(2, 1), (5, 0.125)]), (9, [(5, 1), (9, 0.125)])]
    both = [(4, other), (4, good)]
    yield seek('generation', 'generation', rows, pos=4, gen=3, gens=both)
    yield seek('stale', 'stale', rows, pos=4, gen=1, gens=[(4, other), (3, good)])
    yield seek('prefix', 'prefix', rows, pos=4, gen=1, gens=both, window=[5, 5, 9])
    yield seek('count', 'count', rows, pos=4, gen=1, gens=both, drafts=1)
    yield seek('cold', 'cold', rows, pos=4, gen=1, gens=both, td=0)
    yield seek('gap', 'gap', rows, pos=4, gen=1, gens=[(4, other), (4, [(2, []), *good[1:]])])
    yield seek('no-opt-in', 'route', rows, pos=4, gen=1, gens=both, ops=SAMPLE | VERIFY)
    full = [[(0, 0), (1, -1), (2, 0), (3, -2), (4, 0.5), (5, 0)]]*4
    yield seek('full-route', 'route', full, pos=4, gen=1, gens=both, ops=7, screened=False)
    long = [(i, 1 - i/1024) for i in range(512)]
    yield Launch('record-cap', [[(i, -i/64) for i in range(0, 90, 3)], two], gens=[(0, [(30, long, 600)]), none])
    yield Launch('overflow', [[(i, 0) for i in range(2049)], two], ops=7, flags=0x80, gens=[(0, [good[0]]), none])
    yield Launch('hot', [three, two], t=1.25, ops=7, gens=[(0, [good[0]]), none])

    # Seeded records: some tokens missing, some foreign, at a drafter's own temperature.
    rng = random.Random(0x1403)
    for j in range(48):
        rows, drafts = [], []
        for r in range(4):
            ids = rng.sample(range(1 << 32), 24)
            row = [(i, f32(rng.uniform(-3, 3))) for i in ids[:rng.randint(2, 20)]]
            seen = [(i, f32(x + Q(rng.randint(-8, 8), 8))) for i, x in row if rng.random() < 0.75]
            seen += [(i, f32(rng.uniform(-3, 2))) for i in ids[20:20+rng.randint(0 if seen else 1, 4)]]
            record = [(i, f32(w)) for i, w in rank(seen, f32(0.6), f32(0.005))]
            rows.append(row)
            drafts.append((rng.choices(record, [float(w) for _, w in record])[0][0], record))
        pos = rng.getrandbits(56)
        yield Launch(f'seeded/{j}', rows, seed=rng.getrandbits(64), pos=pos, gen=j & 1, ops=(5, 7)[j // 2 % 2],
                     t=(0.5, 0.75, 0.9, 1)[j % 4], min_p=(0.005, 0.05)[j // 4 % 2], k=(0, 0, 3)[j % 3],
                     p=(1, 0.75, 0.9)[j // 3 % 3], stops=[drafts[1][0]] if j % 5 == 0 else [], flags=j % 2,
                     gens=[(pos, drafts[:3])]*2)
    # Unequal weights without records, committed in the same call. Rows cross a pre-pass partition.
    for j in range(12):
        size, screened = (4097, False) if j % 3 == 0 else (12, j % 3 == 1)
        rows = [[(i, f32(rng.uniform(-1, 2) if size == 12 or i % 512 == 0 else -9)) for i in range(size)]
                for _ in range(2 if size > 12 else 4)]
        at = dict(seed=rng.getrandbits(64), pos=rng.getrandbits(56), t=(0.75, 1)[j % 2], ops=3, screened=screened)
        first = Launch('', rows, **at).tokens()
        window = first[:-1] if j % 2 else [first[0]] + [NAN]*(len(rows)-2)
        yield Launch(f'commit/{j}', rows, window=window, stops=first[1:2] if j % 4 == 3 else [], **at)


CENSUS = {'plain': 126, 'no-share': 1, 'certain': 32, 'accepted': 45, 'residual': 45,
          'residual, draft cut': 36, 'empty': 2, 'greedy': 3}
FAULTS = [  # case, source text, edit, oracle fault
    ('accept/tie', b'SPK_STREAM_ACCEPT) < __ddiv_rn', b'SPK_STREAM_ACCEPT) <= __ddiv_rn', 'accept-tie'),
    ('residual/tie', b'if (u < cum) break;', b'if (u <= cum) break;', 'residual-tie'),
    ('clip', b'sw[i] = left > 0.0 ? left : 0.0;', b'sw[i] = left;', 'no-clip'),
    ('subtract', b'__dsub_rn(__ddiv_rn(sw[i], z), q);', b'__ddiv_rn(sw[i], z);', 'no-subtract'),
    ('empty/outside', b'target > 0.0 ? draft : sid[0]', b'draft', 'fallback'),
    ('generation', b'(ctl->draft_gen & 1u)', b'0', 'generation'),
    ('stale', b' && gen->position == position;', b';', 'stale'),
    ('prefix', b'same = same && r < k &&', b'same = gen && r < k &&', 'prefix'),
    ('count', b'same && r < k &&', b'same &&', 'count'),
]


def check(args, tmp):
    require(sys.byteorder == 'little', 'requires little-endian host')
    source = {}
    for name, digest in FILES.items():
        source[name] = subprocess.check_output(['git', '--no-replace-objects', '-C', args.sparkplug,
                                                'show', f'{PIN}:crates/sparkplug-cuda/{name}'])
        require(hashlib.sha256(source[name]).hexdigest() == digest, f'pin mismatch {name}')
    adapter, core = ROOT/'adapters/sparkplug', ROOT/'emu'
    flags = ['g++', '-std=c++17', '-O2', '-fno-fast-math', '-ffp-contract=off', '-fno-strict-aliasing',
             '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-I', adapter, '-I', core, '-I', core/'include']
    if args.sanitize:
        flags.extend(['-fsanitize=undefined', '-fno-sanitize-recover=all'])

    def unpack(at, edit=None):
        """A private copy of the pinned files for each build, so builds can overlap."""
        for file, raw in source.items():
            if edit and file == 'kernels/k14_sample.cu':
                require(raw.count(edit[0]) == 1, 'mutation site drift')
                raw = raw.replace(*edit)
            (at/file).parent.mkdir(parents=True, exist_ok=True)
            (at/file).write_bytes(raw)
        return [x for d in ('kernels', 'include', 'shim') for x in ('-I', at/d)]

    def build(name, edit=None):
        at = tmp/name
        gates = ['-DSPARKPLUG_EMU_'+s for s in GATES]
        run(*flags, *unpack(at, edit), *gates, '-c', HERE/'probe.cpp', '-o', at/'probe.o')
        run(*flags, at/'probe.o', *objects, '-Wl,--no-undefined', '-o', at/'probe')
        return at/'probe'

    def launch(exe, payloads):
        return subprocess.run([exe], input=struct.pack('<I', len(payloads)) + b''.join(payloads),
                              capture_output=True, timeout=90)

    def compare(exe, records):
        p = launch(exe, [payload for _, payload, _ in records])
        require(not p.returncode and not p.stderr, p.stderr.decode())
        require(len(p.stdout) == RESULT*len(records), 'unexpected output size')
        for i, (name, _, expected) in enumerate(records):
            got = p.stdout[i*RESULT:(i+1)*RESULT]
            j = next((j for j in range(RESULT) if got[j] != expected[j]), None)
            require(j is None, f'{name} offset {j}: got {got[j or 0]}, expected {expected[j or 0]}')

    with ThreadPoolExecutor(4) as pool:
        includes = unpack(tmp/'core')
        parts = [core/'api.cpp', core/'cuda_emu.cpp', adapter/'runtime.cpp']
        objects = [tmp/(src.stem+'.o') for src in parts]
        list(pool.map(lambda src, obj: run(*flags, *includes, '-c', src, '-o', obj), parts, objects))
        plain = pool.submit(build, 'plain')
        wrong = [(f, pool.submit(build, f[3], f[1:3])) for f in FAULTS] if args.mutate else []

        cases = {c.name: c for c in vectors()}
        records = {name: (name, *c.images()) for name, c in cases.items()}
        census = Counter(b for c in cases.values() for b in c.branches)
        require(census == CENSUS and len(cases) == 81, f'case drift {len(cases)} {census}')
        compare(plain.result(), list(records.values()))
        print(f'PASS 8 pins, {len(cases)} launches, {sum(census.values())} rows', CENSUS)

        # The first logit is token 9's. Minus infinity drops it, as if it were no candidate.
        # A best logit that is infinite or NaN has no weight, and is taken without a draw.
        c = cases['subtract']
        payload, image = records['subtract'][1:]
        fewer = Launch('', [c.rows[0][1:], c.rows[1]], seed=c.seed, gens=c.gens).tokens()
        logit, weight = 24 + 512 + 40, len(payload) - 2*28800 + 16 + 2056 + 4

        def patched(at, word):
            return payload[:at] + struct.pack('<I', word) + payload[at+4:]

        compare(plain.result(), [
            (f'logit {word:x}', patched(logit, word), image[:516] + struct.pack('<I', token) + image[520:])
            for word, token in ((0xff800000, fewer[0]), (0x7f800000, 9), (NAN, 9))])
        p = launch(plain.result(), [patched(weight, NAN)])
        require(p.returncode == -signal.SIGABRT and not p.stdout and
                p.stderr.startswith(b'cuda_emu: double RN requires finite operands'), 'NaN weight must stop')
        print('PASS 3 nonfinite logits, 1 NaN record weight refused')

        for (name, old, new, fault), exe in wrong:
            payload, bad = cases[name].images(fault)
            require(bad != records[name][2], f'inert {fault}')
            compare(exe.result(), [(fault, payload, bad)])
            print(f'caught {fault}: {cases[name].tokens()} -> {cases[name].tokens(fault)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sparkplug', type=Path)
    parser.add_argument('--mutate', action='store_true')
    parser.add_argument('--sanitize', action='store_true')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as work:
        check(parser.parse_args(), Path(work))
