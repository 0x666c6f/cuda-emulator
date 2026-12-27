# SPDX-License-Identifier: Apache-2.0
"""Finite SHORT model for the CPU tensor path. Inputs are in logical position order."""
from ctypes import CDLL, c_float
from functools import lru_cache
from math import fsum, sqrt, inf
from struct import pack, unpack, pack_into

lib = CDLL("libm.so.6")
exp = lib.expf
exp.argtypes = [c_float]
exp.restype = c_float
fma = lib.fmaf
fma.argtypes = [c_float]*3
fma.restype = c_float
ROOM = 24 * (64 + 10 * 480)


def f(x):
    return c_float(x).value


def bf(x):
    lo, hi = unpack('<HH', pack('<f', x))
    return hi + (lo > 32768 or (lo == 32768 and hi % 2 == 1))


def wide(bits):
    return unpack('<f', pack('<HH', 0, bits))[0]


def e4(code):
    e, m = divmod(code & 127, 8)
    assert (e, m) != (15, 7)
    v = m/512 if not e else (1 + m/8) * 2**(e-7)
    return -v if code & 128 else v


def add32(xs):
    a = list(xs) + [0.] * (32 - len(xs))
    for n in (16, 8, 4, 2, 1):
        a = [f(x+y) for x,y in zip(a[:n], a[n:])]
    return a[0]


def dot(a, b, acc=0.):
    # BF16 and E4M3 products are exact in binary64 here. Round once per 16 terms.
    return f(fsum([acc] + [x*y for x,y in zip(a,b)]))


def score(q, rec):
    k, _, scales = rec
    # The two 80-channel contributions straddle the 128-channel scale change.
    def group(begin, end):
        total = 0.
        for i in range(begin, end, 16):
            total = dot(q[i:i+16], k[i:i+16], total)
        return total
    l = f(group(0,80)*scales[0])
    r = fma(group(128,160),scales[1],f(group(80,128)*scales[0]))
    return f(f(l+r)*f(1/f(sqrt(160))))


def chunk(q, records, prior):
    m0,z0,v0 = prior
    if not records:
        return prior
    scores = [score(q,rec) for rec in records]
    mx = max(m0, max(scores))
    scale = exp(f(m0-mx))
    weights = [exp(f(s-mx)) for s in scores]
    z = fma(z0,scale,add32(weights))
    acc = []
    for group in range(2):
        ws = [f(w*rec[2][group+2]) for w,rec in zip(weights,records)]
        high = [wide(bf(x)) for x in ws]
        low = [wide(bf(f(x-y))) for x,y in zip(ws,high)]
        for c in (range(128) if group == 0 else range(128,160)):
            vals = [rec[1][c] for rec in records]
            subtotal = 0.
            for i in (0,16):
                for part in (high, low):
                    subtotal = dot(vals[i:i+16],part[i:i+16],subtotal)
            acc.append(fma(v0[c],scale,subtotal))
    return mx,z,acc


def merge(blocks, fault):
    mx = max(b[0] for b in blocks)
    w = [exp(f(m-mx)) if z else 0. for m,z,_ in blocks]
    z = add32([f(x*b[1]) for x,b in zip(w,blocks)])
    acc = [0.]*160
    for i,(_,_,v) in enumerate(blocks):
        if w[i] and not (fault == 'merge8' and i == 8):
            acc = [fma(w[i],x,y) for x,y in zip(v,acc)]
    return mx,z,acc


@lru_cache(None)
def decode(row):
    return [e4(c) for c in row[:160]], [e4(c) for c in row[160:320]], unpack('<4f',row[320:])


def oracle(qkv, rows, end, split, fault):
    # Selections are 0..end plus -1 padding. Mutants affect the first page crossing.
    idx = list(range(end+1))
    if fault == 'wrap':
        idx = [s % 256 for s in idx]
    if fault == 'skip' and end >= 256:
        # Keep the hole at lane zero of chunk eight. With at most one other
        # active lane the sum and 16-wide product are invariant to its offset.
        idx.remove(256)
    data = [decode(rows[i]) for i in idx]
    out, parts = bytearray(), bytearray(ROOM*4 if split else 0)
    for h in range(3):
        q = [wide(x) for x in unpack('<160H',qkv[h*320:(h+1)*320])]
        empty = (-inf, 0., [0.]*160)
        total = empty
        blocks = []
        for b in range(10):
            total = chunk(q, data[32*b:32*b+32], empty if split else total)
            if split:
                blocks.append(total)
                pack_into('<2f',parts,(10*h+b)*8,*total[:2])
                pack_into('<160f',parts,4*(64+480*b+160*h),*total[2])
        if split:
            total = merge(blocks,fault)
        _,z,v = total
        out.extend(pack('<160H',*(bf(f(x/z)) for x in v)))
    return bytes(out), bytes(parts)
