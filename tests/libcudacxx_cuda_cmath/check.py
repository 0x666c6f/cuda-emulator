# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs IN | OUT [--digests]: cuda_cmath.cu's round_down, neg, ipow and prev_power_of_two of 8 integer types, exactly, and gb10.txt."""
import hashlib, pathlib, random, struct, sys
N, K = 4096, 32
TYPES = [(8, True), (8, False), (16, True), (16, False), (32, True), (32, False), (64, True), (64, False)]


def rows():
    r = random.Random('cuda_cmath'); edges = [0, 1, 2, 3, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, (1 << 63) - 1, 1 << 63, (1 << 64) - 1]
    return [tuple(r.choice(edges) if r.random() < 0.3 else r.getrandbits(64) if r.random() < 0.7 else r.getrandbits(r.randint(1, 20)) for _ in range(3)) for _ in range(N)]


def model(a, b, c):
    out = []
    for n, signed in TYPES:
        m = (1 << n) - 1; top = (1 << (n - 1)) - 1 if signed else m
        sx = lambda v: (v & m) - (1 << n) if signed and (v & m) >> (n - 1) else v & m
        ra = sx(a) & top; rb = sx(b) & top or 1
        w = [(ra // rb * rb) & m, (-(a & m)) & m]
        if signed:
            most = {8: 3, 16: 6, 32: 13, 64: 27}[n]; base = c % 11 - 5; e = (c >> 8) % (most + 3) - 2
            if base == 0 and e < 0: e = 0
            p = 1 if e == 0 or base == 1 else base ** e if e > 0 else 0  # a negative exponent gives 0, but for base 1
            w.append(int(p) & m)
        else:
            w.append(pow(c & m, (c >> 8) % 70, 1 << n))
        w.append(0 if ra == 0 else 1 << (ra.bit_length() - 1))
        out += w
    return out


def packed(rs): return b''.join(struct.pack('<3Q', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data))
    bad = [(i, [j for j in range(K) if got[i][j] != model(*x)[j]]) for i, x in enumerate(X) if list(got[i]) != model(*x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad: print(len(bad), 'rows not as <cuda/cmath> says; the first', X[bad[0][0]], 'words', bad[0][1], [hex(got[bad[0][0]][j]) for j in bad[0][1]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 4,096 answers of 32 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as <cuda/cmath> says'); sys.exit(bool(miss or bad))
