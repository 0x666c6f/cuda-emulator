"""Dense integer oracle and independent scatter into PTX register fragments."""
import argparse
import hashlib
from pathlib import Path
import random
import resource
import signal
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PIN = 'daa208b9142bcdd594e85aae89a371ba24d63e94'
MASK = 2**32 - 1
HI, LO = 2**31 - 1, -2**31


def require(ok, text):
    if not ok:
        raise SystemExit(text)


def snippets(repo, tmp):
    def source(name, sha):
        data = subprocess.check_output(['git', '--no-replace-objects', '-C', repo, 'show',
                                        f'{PIN}:crates/sparkplug-cuda/kernels/{name}'])
        require(hashlib.sha256(data).hexdigest() == sha, f'wrong {name}')
        return data.splitlines(keepends=True)
    lin = source('k03_linear.cuh', 'b3883b421774d56895ffa6b07f4bae4e98afae70841450fc930a4cc00bf009ef')
    bat = source('k03_batch.cu', '2f9f5f246f4ab7199482deaafdde73b78de466f807af6cd4b61f7ededa10ebf1')
    (tmp / 'constants.inc').write_bytes(b''.join(lin[208:210] + bat[62:63]))
    (tmp / 'calls.inc').write_bytes(b''.join(bat[210:216] + bat[222:224]))


def vectors(batch):
    rng = random.Random(183)
    data, expected = bytearray(), []

    def tile(a, b, c, zero=None):
        # Scatter by matrix coordinates, independently of the C++ lane loop.
        words = [[0] * 10 for _ in range(32)]
        for r in range(16):
            for k in range(32):
                w = words[4 * (r % 8) + (k % 16) // 4]
                if batch:  # raw INT4 nibbles and row zero points before u4_codes_lo/hi
                    slot = (k % 4) // 2 * 4 + (r // 8) * 2 + k % 2
                    w[k // 16] |= a[r][k] << (4 * slot)
                    w[2 + r // 8] = zero[r]
                else:
                    w[2 * (k // 16) + r // 8] |= (a[r][k] & 255) << (8 * (k % 4))
        for k in range(32):
            for j in range(8):
                w = words[4 * j + (k % 16) // 4]
                w[4 + k // 16] |= (b[k][j] & 255) << (8 * (k % 4))
        out = [None] * 128
        for r in range(16):
            for j in range(8):
                lane, reg = 4 * (r % 8) + j // 2, 2 * (r // 8) + j % 2
                if batch:
                    value = 0x4b400000 + sum((a[r][k] - zero[r]) * (b[k][j] - 8) for k in range(32))
                else:
                    words[lane][6 + reg] = c[r][j] & MASK
                    value = c[r][j] + sum(a[r][k] * b[k][j] for k in range(32))
                out[4 * lane + reg] = value & MASK
        expected.extend(out)
        for w in words:
            data.extend(struct.pack('=10I', *w))

    def matrix(h, w, f):
        return [[f(i, j) for j in range(w)] for i in range(h)]

    if batch:
        for i in range(16):
            tile(matrix(16, 32, lambda *_: rng.randrange(16)), matrix(32, 8, lambda k, j: ((k * 8 + j + 37 * i) % 256) - 128),
                 None, [(r + i) % 16 for r in range(16)])
    else:
        for sign, start in [(-128, HI), (127, LO)]:
            tile([[-128] * 32] * 16, [[sign] * 8] * 32, [[start] * 8] * 16)
        for p in range(32):
            tile(matrix(16, 32, lambda r, k: r + 1 if k == p else 0),
                 matrix(32, 8, lambda k, j: j - 8 if k == p else 0),
                 matrix(16, 8, lambda r, j: 1000 + r * 8 + j))
        for x in range(-128, 128, 16):
            for y in range(-128, 128, 8):
                tile(matrix(16, 32, lambda r, k: x + r if k == 0 else 0),
                     matrix(32, 8, lambda k, j: y + j if k == 0 else 0), [[0] * 8] * 16)
        for _ in range(12):
            def s8(*_):
                return rng.randrange(-128, 128)
            tile(matrix(16, 32, s8), matrix(32, 8, s8), matrix(16, 8, lambda *_: rng.randint(LO, HI)))
    return struct.pack('=I', len(expected) // 128) + data, expected


def run(binary, mode, tape, expected):
    got = subprocess.run([binary, mode], input=tape, capture_output=True, check=True, timeout=60)
    require(not got.stderr, got.stderr)
    return struct.unpack(f'={len(expected)}I', got.stdout)


def compare(binary, mode, tape, expected):
    for i, (x, y) in enumerate(zip(run(binary, mode, tape, expected), expected)):
        require(x == y, f'{mode} tile {i//128} lane {i//4%32} D{i%4}: {x:08x} != {y:08x}')
    print(mode, len(expected) // 128, 'tiles,', len(expected), 'exact words')


def refusals(binary):
    cases = {'host': 'mma_s8 outside a running fiber', 'partial': 'a warp instruction this lane does not take part in',
             'mixed': 'the lanes of a warp are at different instructions'}
    for mode in ('unsigned', 'saturate'):
        cases[mode] = 'an instruction the emulator does not have'
    for mode in ('null-a', 'null-b', 'null-c', 'null-d', 'offset'):
        cases[mode] = 'mma_s8 needs aligned nonnull fragments'
    for mode, msg in cases.items():
        p = subprocess.run([binary, mode], capture_output=True, timeout=10)
        require(p.returncode == -signal.SIGABRT and p.stderr.startswith(f'cuda_emu: {msg} ('.encode()),
                f'{mode}: {p.returncode} {p.stderr}')
    print(len(cases), 'expected aborts with diagnostic')


def mutations(build, inc, tmp, tape, expected):
    # First output in tile 0 overflows high, tile 1 low, tile 2 is 1000 + 1*(-8).
    header = (inc / 'mma_s8.h').read_text()
    # A full dot changes C by at most 2**19. Detect a sign crossing near
    # INT32_MIN or INT32_MAX, as opposed to a sign crossing near zero.
    high = '= (lanes[lane]->in[6 + j] <= INT32_MAX && sum > INT32_MAX && sum < 0x80100000u) ? INT32_MAX : sum;'
    low = '= (lanes[lane]->in[6 + j] > INT32_MAX && sum <= INT32_MAX && sum > 0x7ff00000u) ? 0x80000000u : sum;'
    for name, old, new, i, bad in [
        ('unsigned-A', 'byte(in[2 * half], i)', '(byte(in[2 * half], i) & 255)', 0, HI - 524288),
        ('unsigned-B', 'byte(in[4 + half], i)', '(byte(in[4 + half], i) & 255)', 0, HI - 524288),
        ('row', '8 * (j / 2)', '8 * (1 - j / 2)', 256, 928),
        ('column', '+ j % 2', '+ (1 - j % 2)', 256, 993),
        ('byte', 'byte(in[4 + half], i)', 'byte(in[4 + half], 3 - i)', 256, 1000),
        ('missing-half', 'k < 32', 'k < 16', 0, HI + 262144),
        ('wrong-C', 'in[6 + j]', 'in[6 + (j ^ 1)]', 256, 993),
        ('clamp-high', '= sum;', high, 0, HI),
        ('clamp-low', '= sum;', low, 128, LO),
    ]:
        require(header.count(old) == 1, name)
        (tmp / 'mma_s8.h').write_text(header.replace(old, new))
        got = run(build(), 'dot', tape, expected)
        require(got[i] == bad & MASK and got[i] != expected[i], f'missed {name}: {got[i]:08x}')
        print(f'{name} word {i}: predicted {got[i]:08x} vs correct {expected[i]:08x}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sparkplug', type=Path)
    parser.add_argument('--package', type=Path)
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--mutate', action='store_true')
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        inc = args.package / 'include/sparkplug-cuda-emulator' if args.package else ROOT / 'emu'
        flags = ['g++', '-std=c++17', '-O3', '-ffp-contract=off', '-fno-strict-aliasing',
                 '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-I', tmp, '-I', inc, '-I', inc / 'include']
        if args.sanitize:
            flags += ['-O1', '-fsanitize=undefined', '-fno-sanitize-recover=all']
        if args.sparkplug:
            snippets(args.sparkplug, tmp)
            flags.append('-DK03_SOURCE')
        if args.package:
            objects = list(args.package.glob('lib*/libsparkplug_cuda_sim.a'))
            require(len(objects) == 1, 'expected one installed library')
        else:
            objects = [tmp / 'api.o', tmp / 'cuda_emu.o']
            for obj in objects:
                subprocess.run([*flags, '-c', inc / (obj.stem + '.cpp'), '-o', obj], check=True)

        def build():
            exe = tmp / 'warp'
            subprocess.run([*flags, HERE / 'warp.cpp', *objects, '-o', exe], check=True)
            return exe

        binary = build()
        dot = vectors(False)
        compare(binary, 'dot', *dot)
        refusals(binary)
        paired = list(dot[1])
        for i in range(0, len(paired), 2):
            lo, hi = struct.unpack_from('=2I', dot[0], 4 + (i // 4 * 10 + 6 + i % 4) * 4)
            paired[i + 1] = (paired[i + 1] + lo - hi) & MASK
        compare(binary, 'paired', dot[0], paired)
        if args.sparkplug:
            compare(binary, 'batch', *vectors(True))
        if args.mutate:
            mutations(build, inc, tmp, *dot)


if __name__ == '__main__':
    main()
