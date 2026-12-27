# SPDX-License-Identifier: Apache-2.0
"""Sparkplug's unchanged k_dsa_extend (K11, SPK_DSA_EXTEND) on the CPU against a scalar oracle.

    python3 tests/k11_extend/check.py [--mutate] [--sanitize] SPARKPLUG_GIT_REPOSITORY

Exit 0: every launch, refusal and, with --mutate, every fault is as predicted. Exit 1: anything else."""
import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import lru_cache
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
ROOT = HERE.parents[1]
ADAPTER, CORE = ROOT / 'adapters/sparkplug', ROOT / 'emu'
PIN = 'daa208b9142bcdd594e85aae89a371ba24d63e94'
CRATE = 'crates/sparkplug-cuda/'
FILES = ('kernels/k11_dsa.cu', 'kernels/common.cuh', 'kernels/spk_l2hint.cuh', 'include/sparkplug_cuda.h', 'shim/rt_internal.h')
K11, COMMON = FILES[:2]
EXTEND, TOPK, EXTRA, PAGE, UNMAPPED = 8, 2, 32, 256, 0xFFFFFFFF
OK, INVALID, UNSUPPORTED = 0, 4, 2
NO_RT, NO_ARGS, NO_QKV, NO_FROM, NO_SEL, NO_CTL, NO_SLOT = (1 << i for i in range(7))
SEEDS = 1, 2, 3
NAN, INF, NEG_ZERO = 0x7FC0, 0x7F80, 0x8000


def need(ok, what):
    if not ok:
        sys.exit(f'FAIL {what}')


# ---- the oracle: rationals and a table of the 127 finite E4M3 magnitudes; no bit tricks

E4M3 = [Fraction(m, 8) * Fraction(2) ** -6 if e == 0 else (1 + Fraction(m, 8)) * Fraction(2) ** (e - 7)
        for e in range(16) for m in range(8)][:127]


def magnitude(bits):
    """|BF16|: a rational, 'inf' or None for a NaN."""
    e, m = bits >> 7 & 255, bits & 127
    if e == 255:
        return None if m else 'inf'
    return Fraction(m, 128) * Fraction(2) ** -126 if e == 0 else (1 + Fraction(m, 128)) * Fraction(2) ** (e - 127)


def scale(group, fault=None):
    """The exponent of the smallest normal power of two at or above the largest magnitude / 448; 0 for none, zero and infinity."""
    sizes = [a for a in map(magnitude, group) if a is not None]
    if 'inf' in sizes or not any(sizes):
        return 0
    top, e = max(sizes) / 448, -126
    while Fraction(2) ** e < top:
        e += 1
    return e - 1 if fault == 'scale rounded down' and Fraction(2) ** e != top and e > -126 else e


@lru_cache(None)
def code(bits, e, ties_up=False):
    """The nearest E4M3 code of a BF16 value over 2^e, ties to the even one."""
    a, sign = magnitude(bits), bits >> 8 & 0x80
    if a is None:
        return 0x7F
    if a == 'inf' or a / Fraction(2) ** e >= 448:
        return sign | 0x7E
    a /= Fraction(2) ** e
    hi = bisect_left(E4M3, a)
    if E4M3[hi] == a:
        return sign | hi
    below, above = a - E4M3[hi - 1], E4M3[hi] - a
    return sign | (hi if above < below or above == below and (ties_up or hi % 2 == 0) else hi - 1)


def kv_row(keys, values, fault=None):
    codes, scales = b'', b''
    for x in (keys, values):
        for g in range(0, len(x), 128):
            group = x[g:g + 128]
            e = scale(group[:96] if fault == 'a warp left out of the maximum' else group, fault)
            codes += bytes(code(b, e, fault == 'ties away from zero') for b in group)
            scales += struct.pack('<f', 2.0 ** e)
    return codes + scales


def width(hd):
    return 2 * hd + 8 * ((hd + 127) // 128)


# ---- a call

class Entry:
    """One slot: its step and its KV rows. `image` is `records` rows of filler that begin at record `first`."""

    def __init__(self, position, commit=0, capacity=None, layers=16, table=None, first=0, records=PAGE):
        self.position, self.commit, self.layers, self.table, self.first, self.records = position, commit, layers, table, first, records
        self.capacity = first + records if capacity is None else capacity


class Case:
    def __init__(self, name, entries, j=0, hd=256, topk=2048, heads=2, layer=0, window=3, kv=None, batch=None, stored=None, seed=0):
        self.name, self.entries, self.j, self.hd, self.topk, self.layer, self.window = name, entries, j, hd, topk, layer, window
        self.heads, self.stored = heads, [True] * len(entries) if stored is None else stored
        rng = random.Random(f'{name} {seed}')
        batch = len(entries) > 1 if batch is None else batch
        # The queries in front of an entry's key and value are NaN: one taken for a key shows.
        self.kv = kv or [[self.values(rng, hd) for _ in range(2)] for _ in entries]
        self.qkv = []
        for k, v in self.kv:
            self.qkv += [NAN] * (heads * hd) + k + v
        # Every row of every window has its own numbers, and what lies behind a short context is no selection at all.
        self.rows = [[(e * window + r + 1) * 100000 + i if i < min(s.position, topk) else -77000 - i for i in range(topk)]
                     for e, s in enumerate(entries) for r in range(window)]
        self.args = dict(ops=EXTEND, rows=len(entries), layer=layer, topk=topk, from_ctl=1, row_sel=0, heads=heads, hd=hd,
                         idx_heads=2, idx_dim=16, entry_rows=int(batch), window=window, start=j)
        self.null = 0

    @staticmethod
    def values(rng, hd):
        """BF16 of both signs over some binades, each group at a size of its own, so that no group has another's scale."""
        out = []
        for g in range(0, hd, 128):
            top = rng.randrange(100, 150)
            out += [rng.getrandbits(1) << 15 | rng.randrange(top - 14, top) << 7 | rng.getrandbits(7) for _ in range(min(128, hd - g))]
        return out

    def filler(self, e):
        return bytes((i * 7 + e * 31 + 11) % 251 for i in range(251)) * (self.entries[e].records * width(self.hd) // 251 + 1)

    def encode(self, seed):
        a, block = self.args, lambda b: struct.pack('<I', len(b)) + b
        out = [struct.pack('<14IQ', seed, self.null, *(a[k] for k in a if k != 'start'), a['start']),
               block(struct.pack(f'<{len(self.qkv)}H', *self.qkv)), block(b''.join(struct.pack(f'<{self.topk}i', *r) for r in self.rows)),
               block(self.blank()), struct.pack('<I', len(self.entries))]
        for e, s in enumerate(self.entries):
            table = b'' if s.table is None else struct.pack(f'<{len(s.table)}I', *s.table)
            out += [struct.pack('<QIQI', s.position, s.commit, s.capacity, s.layers), block(table),
                    struct.pack('<Q', s.first * width(self.hd)), block(self.image(e))]
        return b''.join(out)

    def blank(self):
        return b'\x5C' * (4 * len(self.entries) * (self.topk + EXTRA))

    def image(self, e):
        return self.filler(e)[:self.entries[e].records * width(self.hd)]

    def expected(self, fault=None):
        """`sel` and each entry's KV rows afterwards. `fault` is a mistake a kernel could make."""
        sel, images, seen = [], [], []
        for e, s in enumerate(self.entries):
            row = self.rows[(0 if fault == "entry 0's window for all" else e) * self.window + (0 if fault == 'row 0 for the commit row' else s.commit)]
            kept = self.topk if fault == 'a short context taken for a full one' else min(s.position, self.topk)
            drafts = self.j + (fault != 'the newest position left out')
            chosen = row[:kept] + [s.position + i for i in range(drafts)]
            sel += chosen + [-1] * (self.topk + EXTRA - len(chosen))
            position = s.position + (0 if fault == 'the KV row at the step position' else self.j)
            record = self.record(s, position, fault)
            seen.append(record is not None)
            image = self.image(e)
            if record is not None:
                k, v = self.kv[e]
                at = (record - s.first) * width(self.hd)
                need(0 <= at < len(image) and (record - s.first) < s.records, f'{self.name}: a record outside the image')
                row = kv_row(k, k if fault == 'the key for the value' else v, fault)
                image = image[:at] + row + image[at + len(row):]
            images.append(image)
        need(fault or seen == self.stored, f'{self.name}: stored {seen}')
        return struct.pack(f'<{len(sel)}i', *sel), images

    def record(self, s, position, fault):
        if position > s.capacity or position == s.capacity and fault != 'a store at the capacity':
            return None
        if self.layer >= s.layers and fault != 'a KV layer the slot does not have':
            return None
        if s.table is None:
            return position
        page = s.table[position // PAGE]
        if page == UNMAPPED:
            return position % PAGE if fault == 'an unmapped page taken for page 0' else None
        return page * PAGE + (0 if fault == "a page's low position bits dropped" else position % PAGE)


def shaped(hd, tops, spots):
    """Key and value rows whose groups have their largest magnitude at a chosen place."""
    return [[[tops[(x * 2 + i // 128) % len(tops)] if i % 128 == spots[(x + i // 128) % len(spots)] % (min(hd - i // 128 * 128, 128)) else
              (i % 2) << 15 | 0x3000 + i * 37 % 1024 for i in range(hd)] for x in range(2)]]


def cases():
    far = 0x01000002  # a page whose record number needs more than 32 bits
    out = [
        Case('Sparkplug shape, short context', [Entry(700, 2, records=704)]),
        Case('Sparkplug shape, first token', [Entry(0, 1)]),
        Case('Sparkplug shape, long context over pages', [Entry((1 << 20) - 3, 1, 1 << 20, table=[UNMAPPED] * 4095 + [1], records=512)],
             j=2, layer=15),
        Case('most drafts', [Entry(200, 1)], j=31, topk=64, hd=32),
        Case('last position of the capacity', [Entry(37, 0, 40, records=48)], j=2, topk=16, hd=64),
        Case('first position past the capacity', [Entry(37, 2, 40, records=48)], j=3, topk=16, hd=64, stored=[False]),
        Case('a KV layer past the slot', [Entry(9, 1, layers=5)], layer=5, topk=16, hd=64, stored=[False]),
        Case('the last KV layer of the slot', [Entry(9, 1, layers=6)], layer=5, topk=16, hd=64),
        Case('an unmapped page', [Entry(300, 1, 600, table=[1, UNMAPPED, 0], records=512)], topk=40, hd=132, stored=[False]),
        Case('drafts across a page boundary, before', [Entry(254, 1, 600, table=[1, 0, UNMAPPED], records=512)], j=1, topk=40, hd=132),
        Case('drafts across a page boundary, after', [Entry(254, 1, 600, table=[1, 0, UNMAPPED], records=512)], j=2, topk=40, hd=132),
        Case('a record number past 32 bits', [Entry(259, 1, 512, table=[0, far], first=far * PAGE)], topk=40, hd=20),
        Case('two entries, one paged', [Entry(5, 2), Entry(400, 1, 512, table=[UNMAPPED, 0])], j=3, topk=48, hd=160, heads=5),
        Case('one entry of a batch', [Entry(77, 1)], topk=48, hd=128, batch=True),
        Case('sixteen entries', [Entry(1 + 9 * e, e % 3, records=144, layers=4 if e == 11 else 16) for e in range(16)], j=1, topk=60, hd=36,
             layer=4, stored=[e != 11 for e in range(16)]),
    ]
    for topk in (32, 33):
        for position in (topk - 1, topk, topk + 1):
            out.append(Case(f'top-{topk} at position {position}', [Entry(position, position % 3)], j=4, topk=topk, hd=8))
    out += [Case(f'head dimension {hd}', [Entry(3, 1, records=8)], topk=8, hd=hd) for hd in (4, 20, 124, 128, 132, 252, 256)]
    # The largest magnitude: 448 = 0x43E0 times a power of two, one BF16 to each side, the ends of the format, and in each warp.
    for i, tops in enumerate([(0x43E0, 0x43E1, 0x43DF, 0x3FE0), (0x7F7F, 0x7F60, 0xFF7F, 0x7F61), (0x3F80, 0xC3E1, 0xBFE0, 0x5060)]):
        out.append(Case(f'largest magnitudes {i}', [Entry(3, 1, records=8)], topk=8, kv=shaped(256, tops, (0, 40, 95, 127))))
    ties = [s | b for s in (0, NEG_ZERO) for b in range(0x3A00, 0x43E0, 8)]  # halves of E4M3's last place with scale 1
    out.append(Case('ties at scale 1', [Entry(3, 1, records=8)], topk=8, kv=[[(ties[:127] + [0x43E0]) * 2, (ties[-127:] + [0xC3E0]) * 2]]))
    small = [0x43E0] + [s | b for s in (0, NEG_ZERO) for b in (0, 1, 0x3A7F, 0x3A80, 0x3A81, 0x3B00, 0x3B40, 0x3C6F, 0x3C70, 0x3C78, 0x3C80)]
    out.append(Case('E4M3 subnormals', [Entry(3, 1, records=8)], topk=8, hd=92, kv=[[(small * 4), (small[::-1] * 4)]]))
    tiny = [s | b for s in (0, NEG_ZERO) for b in range(64)]
    special = [NAN, 0xFFC1, INF, 0xFF80, 0, NEG_ZERO, 0x3F80, 0xC400, 0x7F7F, 1]
    out.append(Case('BF16 subnormals and zeros', [Entry(3, 1, records=8)], topk=8, kv=[[tiny + [0, NEG_ZERO] * 64, [NEG_ZERO] * 128 + tiny[::-1]]]))
    out.append(Case('NaN and infinity', [Entry(3, 1, records=8)], topk=8,
                    kv=[[special + [0x4000] * 118 + [NAN, 0x4100] * 64, [NAN] * 128 + [0xFFC0] + [0x7F7F] * 126 + [0x0001]]]))
    return out


def refusals():
    """Calls that must be turned down with nothing launched and nothing written: the change, the status, the message."""
    alone = 'K11: extend takes a row per entry, a window and a draft\'s position'
    null, empty = 'K11: extend: null buffer', 'K11: empty geometry'
    shape = 'K11: head_dim {}, idx_dim {} or idx_heads {} is outside what the kernel handles'.format
    table = [
        ('no runtime', dict(null=NO_RT), INVALID, ''), ('no arguments', dict(null=NO_ARGS), INVALID, 'K11: null arguments'),
        ('no slot', dict(null=NO_SLOT), INVALID, 'K11: DSA needs the active-slot record'),
        ('no control block', dict(null=NO_CTL), INVALID, 'K11: null ctl'),
        ('no qkv', dict(null=NO_QKV), INVALID, null), ('no selection to extend', dict(null=NO_FROM), INVALID, null),
        ('no sel', dict(null=NO_SEL), INVALID, null), ('top-0', dict(topk=0), INVALID, null),
        ('no rows', dict(rows=0), INVALID, empty), ('head dimension 0', dict(hd=0), INVALID, empty),
        ('index dimension 0', dict(idx_dim=0), INVALID, empty), ('no index heads', dict(idx_heads=0), INVALID, empty),
        ('KV layer 16', dict(layer=16), INVALID, 'K11: KV layer 16; a slot has 16'),
        ('17 entries', dict(rows=17), INVALID, 'K11: 17 rows are not up to 16 whole entries of 1'),
        ('3 rows in entries of 2', dict(rows=3, entry_rows=2), INVALID, 'K11: 3 rows are not up to 16 whole entries of 2'),
        ('head dimension 260', dict(hd=260), UNSUPPORTED, shape(260, 16, 2)), ('head dimension 30', dict(hd=30), UNSUPPORTED, shape(30, 16, 2)),
        ('together with the top-k', dict(ops=EXTEND | TOPK, rows=1), INVALID, alone), ('no step position', dict(from_ctl=0), INVALID, alone),
        ('the commit row alone', dict(row_sel=1, entry_rows=0), INVALID, alone), ('two rows an entry', dict(entry_rows=2), INVALID, alone),
        ('two rows, no batch', dict(entry_rows=0), INVALID, alone), ('no window', dict(window=0), INVALID, alone),
        ('33 drafts', dict(start=32), INVALID, alone),
    ]
    out = []
    for name, change, status, said in table:
        c = Case(name, [Entry(9, 1, records=16), Entry(4, 2, records=16)], topk=16, hd=32)
        c.null = change.pop('null', 0)
        need(set(change) <= set(c.args), name)
        c.args.update(change)
        out.append((c, status, said))
    return out


# One mistake in a copy of the source each: the file, the text (once in it), what replaces it. The oracle predicts the bytes.
FAULTS = {
    'row 0 for the commit row': (K11, 'p.window + ctl->commit_row) * topk', 'p.window) * topk'),
    "entry 0's window for all": (K11, '((uint64_t)e * p.window + ctl->commit_row)', '((uint64_t)ctl->commit_row)'),
    'a short context taken for a full one': (K11, 'const uint32_t kept = base < topk ? (uint32_t)base : topk;', 'const uint32_t kept = topk;'),
    'the newest position left out': (K11, 'drafts = (uint32_t)p.start_position + 1u;', 'drafts = (uint32_t)p.start_position;'),
    'the KV row at the step position': (K11, 'base + p.start_position, tid, ek, ev, red', 'base, tid, ek, ev, red'),
    'the key for the value': (K11, 'ev = bf16_to_f32(kvs[p.hd + tid]);', 'ev = bf16_to_f32(kvs[tid]);'),
    'a warp left out of the maximum': (K11, 'w < g * 4u + 4u; w++) {\n    ak = fmaxf(ak, red[w][0]);\n    av', 'w < g * 4u + 3u; w++) {\n    ak = fmaxf(ak, red[w][0]);\n    av'),
    'ties away from zero': (K11, '(rem == half && (t & 1u))', '(rem == half)'),
    'scale rounded down': (K11, '__float_as_uint(amax / 448.0f) + 0x7FFFFFu)', '__float_as_uint(fmaxf(amax / 448.0f, amax > 0.0f ? 0x1p-126f : 0.0f)))'),
    'a store at the capacity': (K11, 'if (pos >= sv->capacity_tokens || p.kv_layer', 'if (pos > sv->capacity_tokens || p.kv_layer'),
    'a KV layer the slot does not have': (K11, '|| p.kv_layer >= sv->kv_layers) return;', ') return;'),
    'an unmapped page taken for page 0': (K11, '  const uint64_t rec_at = spk_kv_row(sv, pos);\n  if (rec_at >> SPK_KV_PAGE_SHIFT == SPK_KV_PAGE_UNMAPPED) return;',
                                          '  uint64_t rec_at = spk_kv_row(sv, pos);\n  if (rec_at >> SPK_KV_PAGE_SHIFT == SPK_KV_PAGE_UNMAPPED) rec_at &= 255u;'),
    "a page's low position bits dropped": (COMMON, '| (pos & ((1u << SPK_KV_PAGE_SHIFT) - 1u))', ''),
}
NARROW = (COMMON, '((uint64_t)t[pos >> SPK_KV_PAGE_SHIFT] << SPK_KV_PAGE_SHIFT)', '(uint64_t)(t[pos >> SPK_KV_PAGE_SHIFT] << SPK_KV_PAGE_SHIFT)')
BARRIER = (K11, '  __syncthreads();\n  if (tid < p.hd) put_kv(p, row_at(p.slot', '  if (tid < p.hd) put_kv(p, row_at(p.slot')


# ---- building and running

def run(*cmd, data=None):
    return subprocess.run([str(c) for c in cmd], input=data, capture_output=True, timeout=180)


def sources(repository):
    pins = dict(reversed(line.split()) for line in (ADAPTER / 'source.sha256').read_text().splitlines())
    out = {}
    for name in FILES:
        p = run('git', '--no-replace-objects', '-C', repository, 'show', f'{PIN}:{CRATE}{name}')
        need(p.returncode == 0, f'{name} is not in this repository at {PIN}')
        need(hashlib.sha256(p.stdout).hexdigest() == pins[CRATE + name], f'pin mismatch: {name}')
        out[name] = p.stdout.decode()
    return out


def compiler(tree, sanitize):
    flags = ['-std=c++17', '-O1', '-w', '-fno-fast-math', '-ffp-contract=off', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init']
    if sanitize:
        flags += ['-fsanitize=undefined', '-fno-sanitize-recover=all']
    return ['g++', *flags, *(f'-I{p}' for p in (ADAPTER, CORE, CORE / 'include', *(tree / d for d in ('kernels', 'include', 'shim'))))]


def build(tmp, name, files, objects, edit=None, sanitize=False):
    tree = tmp / name
    for path, text in files.items():
        if edit and path == edit[0]:
            need(text.count(edit[1]) == 1, f'{name}: the text to change is there {text.count(edit[1])} times')
            text = text.replace(edit[1], edit[2])
        (tree / path).parent.mkdir(parents=True, exist_ok=True)
        (tree / path).write_text(text)
    p = run(*compiler(tree, sanitize), HERE / 'probe.cpp', *objects, '-Wl,--no-undefined', '-o', tree / 'probe')
    need(p.returncode == 0, f'{name} does not build\n{p.stderr.decode()[-3000:]}')
    return tree / 'probe'


def play(program, batch):
    """Calls in one process: (status, kept, message, launches, sel, images) of each (case, seed)."""
    p = run(program, data=struct.pack('<I', len(batch)) + b''.join(c.encode(s) for c, s in batch))
    need(p.returncode == 0 and not p.stderr, f'{program.parent.name}: exit {p.returncode} {p.stderr.decode()[:300]}')
    at = 0

    def take(n):
        nonlocal at
        need(at + n <= len(p.stdout), 'short output')
        at += n
        return p.stdout[at - n:at]

    def word():
        return struct.unpack('<I', take(4))[0]

    out = []
    for c, _ in batch:
        status, kept, said = word(), word(), take(word()).decode()
        launches = [(word(), word()) for _ in range(word())]
        out.append((status, kept, said, launches, take(word()), [take(word()) for _ in c.entries]))
    need(at == len(p.stdout), 'output left over')
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sparkplug')
    parser.add_argument('--mutate', action='store_true')
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Known answers, by hand: 1, 448, the smallest normal and subnormal, half of that (a tie to zero), and 17/16 and 19/16 (ties).
    need([code(b, 0) for b in (0x3F80, 0x43E0, 0x3C80, 0x3B00, 0x3A80, 0xBF88, 0x3F98)] == [0x38, 0x7E, 0x08, 0x01, 0x00, 0xB8, 0x3A], 'oracle: codes')
    need([scale([b]) for b in (0x43E0, 0x43E1, 0x3FE0, 0x0001, 0, INF, NAN)] == [0, 1, -8, -126, 0, 0, 0], 'oracle: scales')
    files = sources(args.sparkplug)
    print(f'{len(files)} source hashes')
    todo = cases()
    batch = [(c, s) for c in todo for s in SEEDS]
    want = [c.expected() for c in todo]
    with tempfile.TemporaryDirectory() as t, ThreadPoolExecutor(4) as pool:
        tmp = Path(t)

        def core(source):
            p = run(*compiler(tmp / 'source', args.sanitize), '-c', source, '-o', tmp / (source.stem + '.o'))
            need(p.returncode == 0, p.stderr.decode())
            return tmp / (source.stem + '.o')

        for d in ('kernels', 'include', 'shim'):
            (tmp / 'source' / d).mkdir(parents=True)
        for path, text in files.items():
            (tmp / 'source' / path).write_text(text)
        objects = list(pool.map(core, (CORE / 'api.cpp', CORE / 'cuda_emu.cpp', ADAPTER / 'runtime.cpp')))
        edits = {**FAULTS, 'no barrier': BARRIER} if args.mutate else {}
        narrow = args.mutate and pool.submit(build, tmp, 'narrow', files, objects, NARROW, args.sanitize)
        builds = {name: pool.submit(build, tmp, f'fault{i}', files, objects, edit, args.sanitize) for i, (name, edit) in enumerate(edits.items())}
        program = build(tmp, 'plain', files, objects, sanitize=args.sanitize)

        for (c, seed), got in zip(batch, play(program, batch)):
            sel, images = want[todo.index(c)]
            need(got == (OK, 1, '', [(len(c.entries), 256)], sel, images), f'{c.name}, seed {seed}: {got[:4]}, sel {got[4] == sel}, KV {[a == b for a, b in zip(got[5], images)]}')
        rows = sum(sum(c.stored) for c in todo)
        print(f'{len(todo)} cases x {len(SEEDS)} schedules: every byte of sel and the KV images; '
              f'{rows} KV rows stored, {sum(len(c.entries) for c in todo) - rows} declined')

        turned_down = refusals()
        for (c, status, said), got in zip(turned_down, play(program, [(c, 1) for c, _, _ in turned_down])):
            need(got == (status, 1, said, [], c.blank(), [c.image(e) for e in range(len(c.entries))]), f'refusal, {c.name}: {got[:4]}')
        print(f'{len(turned_down)} refusals before a launch')

        other = Case('top-k', [Entry(9, 1, records=16)], topk=1, hd=32)
        other.args.update(ops=TOPK)
        p = run(program, data=struct.pack('<I', 1) + other.encode(1))
        need(p.returncode == -signal.SIGABRT and b'a launch of another kernel' in p.stderr and not p.stdout, f'another kernel: {p.returncode} {p.stderr}')
        print('a launch of another kernel stops')

        for name, future in builds.items():
            got = play(future.result(), batch)
            need(all(g[:4] == (OK, 1, '', [(len(c.entries), 256)]) for (c, _), g in zip(batch, got)), f'{name}: status or guards')
            found = sum(g[4:] != (*want[todo.index(c)],) for (c, _), g in zip(batch, got))
            need(found, f'{name}: not found')
            if name in FAULTS:
                wrong = [c.expected(name) for c in todo]
                for (c, seed), g in zip(batch, got):
                    need(g[4:] == wrong[todo.index(c)], f'{name}: {c.name}, seed {seed} is wrong in another way than predicted')
            print(f'fault found in {found} of {len(batch)} launches{", bytes as predicted" if name in FAULTS else ""}: {name}')
        if narrow:  # the row lands far below the image, where nothing is mapped
            wide = next(c for c in todo if c.name == 'a record number past 32 bits')
            p = run(narrow.result(), data=struct.pack('<I', 1) + wide.encode(1))
            need(p.returncode == -signal.SIGSEGV and not p.stdout, f'a 32-bit record number: exit {p.returncode}')
            print('fault stops the process: a 32-bit record number')


if __name__ == '__main__':
    main()
