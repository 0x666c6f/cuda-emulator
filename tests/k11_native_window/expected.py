# SPDX-License-Identifier: Apache-2.0
"""The consumer test's inputs, and what its launches have to leave behind, as a scalar program over logical positions.

Every FP32 step is one FP64 operation, made odd where it was not exact, and then rounded once. The rules were read from Sparkplug's
reference/k11.rs and, for x_ln and the scores' order of operations, from k11_dsa.cu. K12 is tests/k12_smqa/oracle.py."""
import heapq
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'k12_smqa'))
import oracle as k12  # noqa: E402  (tests/k12_smqa)

H, HD, IH, ID, TOPK, D, PAGE, PAGES, SPARE, GROUP = 16, 256, 4, 128, 2048, 3072, 256, 4096, 3, 32
ROWS, CAPACITY, QKV, NOUT = GROUP + 1, PAGES * PAGE, (H + 2) * HD, ID + IH
LAST, MIDDLE = CAPACITY - 1, CAPACITY // 2 - 1
POSITION = [LAST, *range(MIDDLE, MIDDLE + GROUP)]  # of each row
MASK = (1 << 64) - 1
FILLER = b'\xA5' * 132


def f32(v):
    return struct.unpack('<f', struct.pack('<f', v))[0]


def bits(v):
    return struct.unpack('<I', struct.pack('<f', v))[0]


def add(p, c):
    """p + c to the nearest FP32, for a p that is exact in FP64: an add, or an fma whose product is p."""
    s = p + c
    t = s - p
    lost = (p - (s - t)) + (c - t)
    if lost and not struct.unpack('<Q', struct.pack('<d', s))[0] & 1:
        s = math.nextafter(s, math.inf if lost > 0 else -math.inf)
    return f32(s)


# ---- inputs, by paged.rs

def mix(i):
    z = i + 0x9E3779B97F4A7C15 & MASK
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9 & MASK
    z = (z ^ z >> 27) * 0x94D049BB133111EB & MASK
    return z ^ z >> 31


def bf16(v):
    b = bits(v)
    return (b >> 16) + ((b & 0xFFFF) + (b >> 16 & 1) > 0x8000)


def noise(indices, scale, bias=0.0):
    """BF16 codes of noise(i, scale) + bias. There are only 2001 values."""
    s = f32(scale)
    codes = [bf16(f32(f32(f32(f32(n / 1000.0) * s) - s) + bias)) for n in range(2001)]
    return [codes[mix(i) % 2001] for i in indices]


def shuffled():
    v = list(range(PAGES + SPARE))
    for i in range(len(v) - 1, 0, -1):
        j = mix(73 ^ i << 20) % (i + 1)
        v[i], v[j] = v[j], v[i]
    return v[:PAGES]


def number(codes):
    return [k12.bf16_value(c) for c in codes]


class Inputs:
    def __init__(self):
        self.codes = [
            noise(range(ROWS * QKV), 4.0),
            noise(((i // D % 61) * D + i % D + 7 for i in range(ROWS * D)), 2.0),
            noise(range(3, ROWS * IH * ID + 3), 2.0),
            noise(range(5, NOUT * D + 5), 0.2),
            noise(range(D), 0.2, 1.0) + noise(range(D, 2 * D), 0.1),
            noise(range(1, ID + 1), 0.2, 1.0) + noise(range(ID + 1, 2 * ID + 1), 0.1)]
        self.qkv, self.x, self.q, self.w, self.qn, self.kn = map(number, self.codes)

    def data(self, layout, seed):
        table = shuffled() if layout == 'shuffled' else range(PAGES)
        head = struct.pack('<2I', PAGES + SPARE * (layout == 'shuffled'), seed)
        return head + b''.join(struct.pack(f'<{len(c)}H', *c) for c in self.codes) + struct.pack(f'<{PAGES}I', *table)


# ---- what a row stores

LEVELS = [k12.E4M3[c] for c in range(127)]


def fp8(values):
    """E4M3 codes and the scale: the power of two at or above the largest size / 448."""
    top, scale = max(map(abs, values)), 1.0
    if top:
        m, e = math.frexp(f32(top / 448.0))
        scale = math.ldexp(1.0, e - (m == 0.5))
    codes = bytearray()
    for v in values:
        a = abs(v) / scale
        near = min(range(127), key=lambda c: (abs(a - LEVELS[c]), c & 1))
        codes.append(near | (math.copysign(1.0, v) < 0) << 7)
    return bytes(codes), struct.pack('<f', scale)


def tree(v):
    while len(v) > 1:
        half = len(v) // 2
        v = [add(a, b) for a, b in zip(v[:half], v[half:])]
    return v[0]


def project(w, x):
    lanes = [0.0] * 64
    for i in range(0, D, 64):
        lanes = [add(a * b, s) for a, b, s in zip(w[i:i + 64], x[i:i + 64], lanes)]
    return tree([add(lanes[2 * i], lanes[2 * i + 1]) for i in range(32)])


def normed(v, mean, var, params):
    n = len(v)
    inv = f32(1.0 / f32(math.sqrt(add(f32(var / n), f32(1e-6)))))
    return [add(f32(f32(add(a, -mean) * inv) * g), b) for a, g, b in zip(v, params[:n], params[n:])]


def by_threads(v, step):
    """K11's sums over x: thread t of 256 takes every 256th from t on, then the warps' trees, then the eight warps in order."""
    acc = [0.0] * 256
    for i in range(0, D, 256):
        acc = [step(a, s) for a, s in zip(v[i:i + 256], acc)]
    total = 0.0
    for w in range(0, 256, 32):
        total = add(total, tree(acc[w:w + 32]))
    return total


def stored(inputs, r):
    """Row r: its KV row, its index key, its head weights, x_ln."""
    k = inputs.qkv[r * QKV + H * HD:(r + 1) * QKV]
    groups = [fp8(k[i:i + 128]) for i in range(0, 2 * HD, 128)]
    x = inputs.x[r * D:(r + 1) * D]
    out = [project(inputs.w[i:i + D], x) for i in range(0, NOUT * D, D)]
    total = square = 0.0
    for v in out[:ID]:
        total = add(total, v)
    mean = f32(total / ID)
    for v in out[:ID]:
        d = add(v, -mean)
        square = add(f32(d * d), square)
    key = b''.join(fp8(normed(out[:ID], mean, square, inputs.kn)))
    hs = f32(1.0 / f32(f32(math.sqrt(ID)) * f32(math.sqrt(IH))))
    xmean = f32(by_threads(x, add) / D)

    def spread(v, s):
        d = add(v, -xmean)
        return add(d * d, s)
    ln = normed(x, xmean, by_threads(x, spread), inputs.qn)
    return b''.join(c for c, _ in groups) + b''.join(s for _, s in groups), key, [f32(v * hs) for v in out[ID:]], [bf16(v) for v in ln]


def score(q, hw, key):
    scale, = struct.unpack('<f', key[ID:])
    k, total = [k12.E4M3[c] for c in key[:ID]], 0.0
    for h in range(IH):
        acc = 0.0
        for a, b in zip(q[h * ID:(h + 1) * ID], k):
            acc = add(a * b, acc)
        total = add(total, f32(hw[h] * max(f32(acc * scale), 0.0)))
    return total


# ---- the script

class Script:
    """The two groups of launches over one record for each logical position. pages: how many entries of the table a position can
    reach; fewer than all is the mistake that check.py makes on purpose."""

    def __init__(self, inputs, rows, layout, pages=PAGES):
        table = shuffled() if layout == 'shuffled' else None
        if table:
            named = {}
            for i in range(PAGES):
                named.setdefault(table[i % pages], []).append(i)
        place = (lambda p: table[(p // PAGE) % pages] * PAGE + p % PAGE) if table else (lambda p: p)
        self.kv, self.keys, self.sel, self.runs, self.scores, self.attn = {}, {}, [None] * ROWS, [], [None] * ROWS, []
        self.inputs, self.rows = inputs, rows
        lines = [[(0, CAPACITY)] for _ in range(GROUP)]
        for group in ([0], range(1, ROWS)):
            for r in group:
                self.kv[place(POSITION[r])], self.keys[place(POSITION[r])] = rows[r][:2]
            seen = {}  # the logical positions of every record that is not filler
            for at in self.keys:
                for page in (named.get(at // PAGE, []) if table else [at // PAGE]):
                    seen[page * PAGE + at % PAGE] = at
            for r in group:
                self.top(r, {p: at for p, at in seen.items() if p <= POSITION[r]})
                lines[r - group[0]] = self.line(r) + self.rest(lines[r - group[0]], POSITION[r] + 1)
            self.runs.append(self.joined(lines))
            for r in group[:2]:
                self.attn.append((r, [place(p) for p in self.sel[r]], dict(self.kv)))  # K12 reads the rows as they are now

    def top(self, r, seen):
        q, hw = self.inputs.q[r * IH * ID:(r + 1) * IH * ID], self.rows[r][2]
        filler, by_key = score(q, hw, FILLER), {}
        for at in set(seen.values()):
            by_key[at] = score(q, hw, self.keys[at])
        special = {p: by_key[at] for p, at in seen.items()}
        candidates, p = [(v, p) for p, v in special.items()], POSITION[r]
        while len(candidates) < TOPK + len(special):  # among equals the higher position, so no other filler can win
            if p not in special:
                candidates.append((filler, p))
            p -= 1
        self.sel[r] = sorted(p for _, p in heapq.nlargest(TOPK, candidates))
        self.scores[r] = filler, special

    def line(self, r):
        """The row of the scratch as (score's bits, positions)."""
        filler, special = self.scores[r]
        out, at = [], 0
        for p in sorted(special):
            out += [(bits(filler), p - at), (bits(special[p]), 1)]
            at = p + 1
        return out + [(bits(filler), POSITION[r] + 1 - at)]

    @staticmethod
    def rest(line, start):
        out, at = [], 0
        for v, n in line:
            out.append((v, max(0, at + n - max(at, start))))
            at += n
        return out

    @staticmethod
    def joined(lines):
        out = []
        for v, n in (run for line in lines for run in line):
            if n and out and out[-1][0] == v:
                out[-1][1] += n
            elif n:
                out.append([v, n])
        return b''.join(struct.pack('<2I', *run) for run in out)

    def exact(self):
        """Everything but K12's output, as the bytes that the probe reports."""
        pack = lambda t, vs: struct.pack(f'<{len(vs)}{t}', *vs)
        out = {'scores after the step': self.runs[0], 'scores after the pass': self.runs[1]}
        for name, records in ('KV rows', self.kv), ('index keys', self.keys):
            out[name] = b''.join(struct.pack('<I', at) + records[at] for at in sorted(records))
        out['head weights'] = b''.join(pack('f', row[2]) for row in self.rows)
        out['x_ln'] = b''.join(pack('H', row[3]) for row in self.rows)
        out['selection'] = b''.join(pack('i', s) for s in self.sel)
        return out

    def attention(self, upto=TOPK):
        """K12 for rows 0, 1 and 2 in FP64: per output its value, and the size that an error of the weights is relative to. With
        upto, what is left when the values of later entries are not added, though their weights are in the sum that divides."""
        out, filler = [], k12.row_values(b'\xA5' * 528, HD)
        for r, places, kv in self.attn:
            q = [self.inputs.qkv[r * QKV + h * HD:r * QKV + (h + 1) * HD] for h in range(H)]
            values = {at: k12.row_values(kv[at], HD) for at in set(places) & set(kv)}
            blocks = [range(upto), range(upto, TOPK)] if upto < TOPK else [range(TOPK)]
            for whole, parts in k12.attend(q, [values.get(at, filler) for at in places], blocks, HD):
                some = parts[0] if parts else whole
                share = math.exp(some.largest - whole.largest) / whole.sum
                out += [(v * share, s * share) for v, s in zip(some.parts, some.sizes)]
        return out
