# SPDX-License-Identifier: Apache-2.0
"""Row-major decode and integer FP16 grid. No warp or register map."""
from array import array
from hashlib import sha256
from struct import pack

MASK = (1 << 64) - 1
PAD = b"\xad" * 128


def mix(i):
    x = (i + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def weights():
    # The two A shapes have identical flattened data but different addressing.
    n = 4096 * 768
    codes = bytes(mix(i) & 255 for i in range(n // 2))
    scales = bytes(64 + mix(i ^ 0x5CA1E) % 128 for i in range(n // 32))
    halves = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
    lut = {s: [pack("<ff", halves[b & 15] * 2.0**(s-128), halves[b >> 4] * 2.0**(s-128))
               for b in range(256)] for s in range(64, 192)}

    def decode(first, data):
        out = bytearray()
        for i, s in enumerate(data, first):
            row = lut[s]
            for b in codes[i*16:i*16+16]:
                out.extend(row[b])
        return bytes(out)

    out = decode(0, scales)
    tail = scales[-4:] + scales[-8:-4]
    bad = out[:-1024] + decode(len(scales) - 8, tail)
    return (codes, scales, out), (codes, scales[:-8] + tail, bad)


def units(h):
    # Signed count of 2^-24 units, including subnormals.
    exp, frac = divmod(h & 32767, 1024)
    n = (1024 + frac) << (exp - 1) if exp else frac
    return -n if h >> 15 else n


def nearest(x, step):
    v, rem = divmod(x, step)
    return v + (2*rem > step or (2*rem == step and v % 2))


def activations(d):
    x, q, scales, out = array("H"), bytearray(), bytearray(), array("f")
    for block in range(256 * 768 // 32):
        mask = 0xbfff if mix(block) & 3 else 0x9fff
        raw = [mix(block * 32 + j) & mask for j in range(32)]
        x.extend(raw)
        vals = [units(h) for h in raw]
        top = max(map(abs, vals))
        if not top:
            raise ValueError("unexpected zero block")
        exponent = top.bit_length() - 1 - 24
        scales.append(exponent + 127)
        step = 1 << (24 + exponent + 2 - 3*d)
        planes = [bytearray(16) for _ in range(d)]
        for j, v in enumerate(vals):
            n = nearest(v, step)
            out.append(n * step * 2.0**-24)
            for place in reversed(range(d)):
                if place:
                    n, rem = divmod(n + 4, 8)
                    digit = rem - 4
                else:
                    digit = n
                if abs(digit) > 4:
                    raise ValueError("unrepresentable digit")
                code = abs(digit) + 8 * (digit < 0)
                planes[place][j // 2] |= code << (4 * (j % 2))
        q.extend(b"".join(planes))
    clean = x.tobytes(), bytes(q), bytes(scales), out.tobytes()
    old = q[-1] >> 4
    new = 2 if old == 1 else 1
    q[-1] = (q[-1] & 15) | (new << 4)
    out[-1] += (new - (-1 if old & 8 else 1) * (old & 7)) * step * 2.0**-24
    return clean, (clean[0], bytes(q), clean[2], out.tobytes())


def tape(planes):
    return b"".join(PAD + p + PAD for p in planes)


def digest(data):
    return sha256(data).hexdigest()


def predict():
    w = weights()
    cases = {"W1": w, "W2": w, "D4": activations(4), "D3": activations(3)}
    report = {}
    for key, (good, bad) in cases.items():
        a, b = good[-1], bad[-1]
        first = next(i for i, (u, v) in enumerate(zip(a, b)) if u != v)
        off = first - first % 4
        if not any(a) or off < len(a) - (1024 if key[0] == "W" else 4):
            raise ValueError(key)
        count = sum(u != v for u, v in zip(memoryview(a).cast("I"), memoryview(b).cast("I")))
        report[key] = dict(clean=list(map(digest, good)), fault=list(map(digest, bad)),
                           first_byte=first, word=off // 4, correct_le=a[off:off+4].hex(),
                           wrong_le=b[off:off+4].hex(), changed_words=count, elements=len(a)//4)
    return cases, report
