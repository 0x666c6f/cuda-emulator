"""Finite dense matrix reference and independent fragment packing. Run from any directory."""
from pathlib import Path
import argparse
import hashlib
import random
import resource
import signal
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def encode(x, half):
    if half:
        return struct.unpack('<H', struct.pack('<e', x))[0]
    bits = struct.unpack('<I', struct.pack('<f', x))[0]
    require(bits & 65535 == 0, 'not representable as BF16')
    return bits >> 16


def units(bits, half=False):
    # All finite inputs are integral multiples of 2^-149. Convert FP16
    # through Python's binary16 decoder. BF16 is the high part of FP32.
    if half:
        f, = struct.unpack('<e', struct.pack('<H', bits))
        bits, = struct.unpack('<I', struct.pack('<f', f))
    e, frac = (bits >> 23) & 255, bits & 0x7fffff
    require(e < 255, 'nonfinite in finite reference')
    x = ((frac + 2**23) << (e - 1)) if e else frac
    return -x if bits >> 31 else x


def rounded(n, truncate=False):
    # Search all positive FP32 codes for the two enclosing values, in
    # units of 2^-298. Use 2^128 as the successor of the largest finite.
    def value(code):
        return 1 << 426 if code == 0x7f800000 else units(code) << 149

    sign = 0x80000000 if n < 0 else 0
    n = abs(n)
    lo, hi = 0, 0x7f800000
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if value(mid) <= n:
            lo = mid
        else:
            hi = mid
    if not truncate and (value(hi) - n, hi % 2) < (n - value(lo), lo % 2):
        lo = hi
    return sign | lo


def pack(op, a, b, c):
    # Scatter dense matrices into source registers by inverse PTX map.
    lanes = [[0] * 10 for _ in range(32)]
    for r in range(16):
        for k in range(16):
            lanes[(r % 8) * 4 + k % 8 // 2][4 + r // 8 + 2 * (k // 8)] |= a[r][k] << (16 * (k % 2))
        for col in range(8):
            lanes[(r % 8) * 4 + col // 2][2 * (r // 8) + col % 2] = c[r][col]
    for k in range(16):
        for col in range(8):
            lanes[4 * col + k % 8 // 2][8 + k // 8] |= b[k][col] << (16 * (k % 2))
    return struct.pack('=I', op) + b''.join(struct.pack('=10I', *lane) for lane in lanes)


def reference(op, a, b, c):
    def decode(h):
        return units(h, True) if op == 0 else units(h << 16)

    rows = [list(map(decode, row)) for row in a]
    cols = [list(map(decode, col)) for col in zip(*b)]
    result = []
    for r, row in enumerate(rows):
        for j, col in enumerate(cols):
            bias = 0 if op == 1 else units(c[r][j]) << 149
            result.append(rounded(bias + sum(x * y for x, y in zip(row, col))))
    return result


def tile(width, fn):
    return [[fn(i, j) for j in range(width)] for i in range(16)]


def exercise(binary):
    def run(data):
        return subprocess.run([binary], input=data, capture_output=True, timeout=30)

    def evaluate(data):
        p = run(data)
        require(not p.returncode and not p.stderr, (p.returncode, p.stderr))
        require(len(p.stdout) * 321 == len(data) * 128, 'wrong output size')
        result = []
        for offset in range(0, len(p.stdout), 512):
            d = struct.unpack_from('=128I', p.stdout, offset)
            # Four words in each lane. First 2 write the top half of D.
            result.append([d[16 * (r % 8) + 4 * (j // 2) + 2 * (r // 8) + j % 2]
                           for r in range(16) for j in range(8)])
        return result

    rng = random.Random(16816)
    records, answers, controls = [], [], []
    for op in range(3):
        def enc(x):
            return encode(x, op == 0)

        def case(a, b, c):
            records.append(pack(op, a, b, c))
            answers.append(reference(op, a, b, c))

        # In every order the sum of absolute values is <= 16*7*7+127.
        a = tile(16, lambda r, k: enc(rng.randint(-7, 7)))
        b = tile(8, lambda k, j: enc(rng.randint(-7, 7)))
        c = tile(8, lambda r, j: struct.unpack('<I', struct.pack('<f', r * 8 + j))[0])
        case(a, b, c)
        for label, x, y in [('rows', [a[1], a[0], *a[2:]], b), ('columns', a, [[v[1], v[0], *v[2:]] for v in b]),
                            ('drop-k15', a, b[:-1] + [[0] * 8])]:
            controls.append((label, pack(op, x, y, c), answers[-1]))
        # Sweep every K slot separately, with unique signed row/column values.
        for pos in range(16):
            case(tile(16, lambda r, k: enc(r - 8 if pos == k else 0)),
                 tile(8, lambda k, j: enc(j - 4 if pos == k else 0)), c)
        # Exact cancellation after very large terms. Zero-C must ignore NaN poison.
        bias = tile(8, lambda *_: 0x7fc00000 if op == 1 else 0x30800000)
        case(tile(16, lambda r, k: enc([32768, -32768, 0][min(k, 2)])),
             tile(8, lambda k, j: enc(32768)), bias)
        if op == 0:
            old = evaluate(pack(3, tile(16, lambda r, k: enc([32768, -32768, 0][min(k, 2)])),
                                tile(8, lambda *_: enc(32768)), bias))
            require(old[0] == [0] * 128 and answers[-1] == [0x30800000] * 128, 'FP64 falsifier')
        # Halfway, odd and even, then one sticky term. Include tiny products,
        # exact zero, overflow, the normal boundary and negative underflow.
        for tiny in (0, 1):
            case(tile(16, lambda r, k: [enc(1), enc(2**-12), tiny][k] if k < 3 else 0),
                 tile(8, lambda k, j: [enc(1), enc((1 + 2 * (j % 2)) * 2**-12), tiny][k] if k < 3 else 0),
                 tile(8, lambda *_: 0))
        for ks in [(0, 1, 2), (2, 1, 0)]:
            v = [enc(1), enc(2**-12), enc(2**-12)]
            m = tile(16, lambda r, k: v[ks[k]] if k < 3 else 0)
            case(m, tile(8, lambda k, j: m[0][k]), tile(8, lambda *_: 0))
            require(answers[-1] == [0x3f800001] * 128, 'order-independent exact dot')
        if op != 0:
            for x, y in [(1, 0x3700), (0x8001, 0x3700), (1, 0x3701), (0x7f7f, 0x7f7f),
                         (0x0080, 0x3f80), (0x7f7f, 0xff7f)]:
                case(tile(16, lambda r, k: x if not k else 0), tile(8, lambda *_: y),
                     tile(8, lambda *_: 0))
            # Largest finite products cancel exactly even across a tiny product.
            case(tile(16, lambda r, k: [0x7f7f, 1, 0xff7f, 0][min(k, 3)]),
                 tile(8, lambda k, j: 0x3f80 if k == 1 else 0x7f7f), tile(8, lambda *_: 0))
        for _ in range(12):
            def finite16():
                return rng.randrange(2) * 32768 + rng.randrange(0x7c00 if op == 0 else 0x7f80)
            case(tile(16, lambda *_: finite16()), tile(8, lambda *_: finite16()),
                 tile(8, lambda *_: rng.randrange(2) * 2**31 + rng.randrange(0x7f800000)))
    data = b''.join(records)
    got = evaluate(data)
    for i, (actual, expected) in enumerate(zip(got, answers)):
        for j, (x, y) in enumerate(zip(actual, expected)):
            require(x == y, f'tile {i} word {j}: {x:08x} != {y:08x}')
    for (name, _, expected), bad in zip(controls, evaluate(b''.join(c[1] for c in controls))):
        require(bad != expected, 'undetected ' + name)
    # Reject nonfinite operands and a warp mixing zero-C and accumulate forms.
    refusals = [(0, 4, 0x7c00), (1, 8, 0x7fc00000), (2, 0, 0xff800000), (4, 0, 0)]
    for op, index, value in refusals:
        bad = bytearray(321 * 4)
        struct.pack_into('=I', bad, 0, op)
        struct.pack_into('=I', bad, 4 * (1 + index), value)
        p = run(bad)
        msg = b'different instructions' if op == 4 else b'nonfinite operand in exact mma'
        require(p.returncode == -signal.SIGABRT and msg in p.stderr and not p.stdout, p.stderr)
    print(f'{len(records)} tiles, {len(got)*128} exact words, {len(controls)} controls, {len(refusals)} refusals')
    print('input', hashlib.sha256(data).hexdigest())
    print('output', hashlib.sha256(b''.join(struct.pack('<128I', *v) for v in got)).hexdigest())
    print('FP16 cancellation: mma_fp16, as a GB10 adds, 00000000, exact 30800000')


def orders():
    # 1 + two half-ULPs. Serial FP32 RN loses each increment.
    # Pairing increments first retains both. A separate odd tie separates RN and RZ.
    one, half = 1 << 298, 1 << 274
    def add(a, b, rz):
        return units(rounded(a + b, rz)) << 149

    for rz in (False, True):
        seq = rounded(add(one, half, rz) + half, rz)
        pair = rounded(add(half, half, rz) + one, rz)
        odd = rounded(one + 3 * half, rz)
        require((seq, pair, odd) == (0x3f800000, 0x3f800001, 0x3f800001 if rz else 0x3f800002),
                'order/rounding witness')
        print('RZ' if rz else 'RN', f'serial {seq:08x} paired {pair:08x} odd tie {odd:08x}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--package', type=Path)
    args = parser.parse_args()
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(temp) / 'warp'
        inc = args.package / 'include/cuda-emulator' if args.package else ROOT / 'emu'
        sources = (list(args.package.glob('lib*/libcuda_emulator_sim.a')) if args.package
                   else [inc / 'cuda_emu.cpp', inc / 'api.cpp'])
        require(len(sources) == (1 if args.package else 2), 'missing or ambiguous library')
        subprocess.run(['g++', '-std=c++17', '-O0' if args.debug else '-O3', '-ffp-contract=off',
                        '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
                        '-I', inc, '-I', inc / 'include', Path(__file__).resolve().with_name('warp.cpp'),
                        *sources, '-o', binary], check=True)
        exercise(binary)
        orders()
