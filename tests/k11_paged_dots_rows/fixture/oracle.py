# SPDX-License-Identifier: Apache-2.0
"""Independent finite SHORT scalar oracle. The output stream includes all padding."""
import math
from struct import pack, unpack

MASK = (1 << 64) - 1
FILL = b'\xa5'
GUARD = FILL * 64


def f(x):
    return unpack('<f', pack('<f', x))[0]


def bf(x):
    high, low = divmod(unpack('<I', pack('<f', x))[0], 65536)
    return high + (low > 32768 or (low == 32768 and high % 2))


def bf_bytes(xs):
    return pack('<%dH' % len(xs), *map(bf, xs))


def bfloat(x):
    return unpack('<f', pack('<HH', 0, bf(x)))[0]


def mix(i):
    z = (i + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def noise(i, scale, bias=0):
    scale = f(scale)
    return bfloat(f(f(f(mix(i) % 2001 / 1000) * scale) - scale) + bias)



def tree(values):
    while len(values) > 1:
        n = len(values) // 2
        values = [f(a+b) for a, b in zip(values[:n], values[n:])]
    return values[0]


def dot(w, x):
    terms = [a*b for a, b in zip(w, x)]  # exact for these BF16 inputs
    return tree([f(a+b) for a, b in zip(terms[::2], terms[1::2])])


def reduce(values, activation):
    # 64 activation values in two 32-element groups. Index keys sum serially.
    if activation:
        return f(tree(values[:32]) + tree(values[32:]))
    acc = 0.0
    for v in values:
        acc = f(acc + v)
    return acc


def norm(xs, params, activation=False):
    n = len(xs)
    mean = f(reduce(xs, activation) / n)
    diff = [f(x - mean) for x in xs]
    var = f(reduce([f(x*x) for x in diff], activation) / n)
    inv = f(1 / f(math.sqrt(f(var + f(1.e-6)))))
    return [f(f(f(d*inv)*g) + b) for d, g, b in zip(diff, params[:n], params[n:])]


# Exhaustive nearest finite E4M3 magnitude; even code wins a tie.
LEVELS = [i/512 if i < 8 else (1 + i%8/8) * 2.0**(i//8 - 7) for i in range(127)]


def fp8(group):
    peak = max(map(abs, group))
    scale = 2.0**math.ceil(math.log2(peak/448)) if peak else 1.0
    def encode(v):
        mag = abs(v)/scale
        near = min(range(127), key=lambda i: (abs(mag-LEVELS[i]), i % 2))
        return near + (128 if math.copysign(1, v) < 0 else 0)
    return bytes(map(encode, group)), pack('<f', scale)


def row(qkv, x, weights, qn, kn, projection):
    groups = [fp8(qkv[i:j]) for i, j in [(480,608), (608,640), (640,768), (768,800)]]
    kv = b''.join(c for c, s in groups) + b''.join(s for c, s in groups)
    scores = [dot(weights[i:i+64], projection) for i in range(0, 1152, 64)]
    ik = b''.join(fp8(norm(scores[:16], kn)))
    hs = f(1/f(4*f(math.sqrt(2))))
    head = pack('<2f', *(s*hs for s in scores[16:]))
    return kv, ik, head, bf_bytes(norm(x, qn, True)), pack('<18f', *scores)


def tables(layout):
    if layout in ('flat', 'identity'):
        return [list(range(6)) for _ in range(3)]
    slots, seed = (1, 11) if layout == 'prefill' else (3, 23)
    pages = list(range(6*slots + 3))
    for i in reversed(range(1, len(pages))):
        j = mix(seed ^ (i << 20)) % (i + 1)
        pages[i], pages[j] = pages[j], pages[i]
    return [pages[i*6:i*6+6] for i in range(slots)]


def images(fault='baseline'):
    inputs, expected, offsets = bytearray(), bytearray(), []
    weights = [noise(i+5, .2) for i in range(18*64)]
    qn = [noise(i, .2, 1) if i < 64 else noise(i, .1) for i in range(128)]
    kn = [noise(i+1, .2, 1) if i < 16 else noise(i+1, .1) for i in range(32)]
    for layout in ('flat', 'identity', 'shuffled', 'prefill'):
        batch = layout != 'prefill'
        pages = tables(layout)
        pooled = layout in ('shuffled', 'prefill')
        for table in pages:
            inputs += pack('<6I', *table) + b'\xff'*104
        inputs += bf_bytes(weights + qn + kn)
        records = 256 * (6*len(pages) + 3 if pooled else 6)
        arenas = 2 if pooled else 6
        kv = [bytearray(FILL*(records*336)) for _ in range(arenas)]
        ik = [bytearray(FILL*(records*20)) for _ in range(arenas)]
        lengths = [255, 766, 768]
        schedules = [[0, 1, 2], [2, 0, 1]] if batch else [[0]]
        for step, slots in enumerate(schedules):
            n = 9 if batch else 333
            for layer in range(2 if batch else 1):
                start = (sum(lengths)+18)*layer + sum(lengths) + n*step if batch else 0
                qkv = [noise(i, 4) for i in range(start*800, (start+n)*800)]
                x = [noise(i % (61*64) + 7, 2) for i in range(start*64, (start+n)*64)]
                inputs += bf_bytes(qkv+x)
                heads, ln, scores = bytearray(), bytearray(), bytearray()
                for r in range(n):
                    slot = slots[r//3] if batch else 0
                    ctl = slots[0] if fault == 'ctl_zero' else slot
                    pos = lengths[ctl] + step*3 + r%3 if batch else r
                    if fault == 'slot_zero':
                        slot = slots[0]
                    table = pages[slots[0] if fault == 'first_table' else slot]
                    page, within = divmod(pos, 256)
                    rec = 256*table[page] + within
                    arena = layer if pooled else 2*slot + layer
                    projected = r % 4 if fault == 'tile_zero' else r
                    v, k, h, z, s = row(qkv[r*800:r*800+800], x[r*64:r*64+64],
                                        weights, qn, kn, x[projected*64:projected*64+64])
                    kv[arena][rec*336:(rec+1)*336] = v
                    ik[arena][rec*20:(rec+1)*20] = k
                    heads += h
                    ln += z
                    scores += s
                scores.extend(FILL*(24*1536*4 - len(scores)))
                def emit(name, data):
                    begin = len(expected)
                    expected.extend(GUARD + data + GUARD)
                    offsets.append((layout, step, layer, name, begin, len(expected)))
                for j in range(arenas):
                    emit('kv'+str(j), kv[j])
                    emit('ik'+str(j), ik[j])
                emit('head', heads)
                emit('x_ln', ln)
                emit('scores', scores)
    return bytes(inputs), bytes(expected), offsets
