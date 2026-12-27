# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the Sparkplug adapter's opt-in fmaxf and fminf."""
import argparse
import hashlib
from pathlib import Path
import struct
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from k11_extend import check as k

PIN = 'daa208b9142bcdd594e85aae89a371ba24d63e94'
SCREEN = 'kernels/k13_screen.cu'
SCREEN_SHA = '17bb93ca61ec2149691b82428ebf91e4ec80dd18158c68dd36ae19ddefb737d5'
NANS = [sign | 0x7f80 | payload for sign in (0, 0x8000) for payload in range(1, 128)]
PAIR = struct.Struct('<II')


def sources(repo, tmp):
    k.need(k.PIN == PIN, 'K11 pin changed')
    files = k.sources(repo)
    screen = k.run('git', '--no-replace-objects', '-C', repo, 'show', f'{PIN}:{k.CRATE}{SCREEN}')
    k.need(screen.returncode == 0 and hashlib.sha256(screen.stdout).hexdigest() == SCREEN_SHA, 'K13 pin mismatch')
    for name, text, line, expected in (
        ('maximum', files[k.K11], 213, 'ak = fmaxf(ak, red[w][0]);'),
        ('minimum', screen.stdout.decode(), 507, 'const float lo = fminf(thr, s_kth);'),
    ):
        statement = text.splitlines()[line - 1]
        k.need(statement.strip() == expected, f'{name} call moved')
        (tmp / (name + '.inc')).write_text(statement + '\n')
    for path, text in files.items():
        (tmp / path).parent.mkdir(exist_ok=True)
        (tmp / path).write_text(text)


def pairs():
    for bf in range(65536):
        x = bf << 16
        yield x, x
        yield x, 0x44000000
        yield 0xc4000000, x
    # Include NaNs whose only payload bit would disappear in BF16.
    edges = [0, 1, 0x007fffff, 0x00800000, 0x3f800000, 0x3f800001,
             0x7f7fffff, 0x7f800000, 0x7f800001, 0x7fbfffff, 0x7fc00000, 0x7fffffff]
    edges += [x | 0x80000000 for x in edges]
    for x in edges:
        for y in edges:
            yield x, y
        for b in NANS:
            yield b << 16, x
            yield x, b << 16


def oracle(a, b):
    # Classify before converting to Python numbers, which may quiet an sNaN.
    nan_a = (a & 0x7fffffff) > 0x7f800000
    nan_b = (b & 0x7fffffff) > 0x7f800000
    if nan_a or nan_b:
        value = 0x7fffffff if nan_a and nan_b else b if nan_a else a
        return value, value
    x, y = struct.unpack('<ff', PAIR.pack(a, b))
    if x == y == 0:
        return a & b, a | b
    return (a, b) if x >= y else (b, a)


def refusals(cc):
    for option in ('-ffast-math', '-ffinite-math-only'):
        p = k.run(*cc, option, '-x', 'c++', '-fsyntax-only', '-', data=b'#include "float_extrema.h"\n')
        k.need(p.returncode != 0 and b'float_extrema requires NaNs and signed zeros' in p.stderr,
               f'expected rejection of {option}')
    print('fast-math and finite-only builds refused')


def scalar(tmp, cc):
    exe = tmp / 'pairs'
    p = k.run(*cc, f'-I{tmp}', HERE / 'pairs.cpp', '-o', exe)
    k.need(p.returncode == 0, p.stderr.decode())
    data = b''.join(PAIR.pack(*ab) for ab in pairs())
    p = k.run(exe, data=data)
    k.need(p.returncode == 0 and not p.stderr and len(p.stdout) == len(data), 'scalar output')
    for (a, b), got in zip(PAIR.iter_unpack(data), PAIR.iter_unpack(p.stdout)):
        want = oracle(a, b)
        if got != want:
            sys.exit(f'FAIL {a:08x}, {b:08x}: max/min {got}, expected {want}')
    print(f'{len(data) // PAIR.size} ordered pairs per operation, all words exact')


def extend(tmp, cc):
    exe = tmp / 'extend'
    p = k.run(*cc, k.HERE / 'probe.cpp', k.CORE / 'api.cpp', k.CORE / 'cuda_emu.cpp',
              k.ADAPTER / 'runtime.cpp', '-Wl,--no-undefined', '-o', exe)
    k.need(p.returncode == 0, p.stderr.decode())
    cases = []
    for value in NANS + [0x4400, 0xc400]:
        key = [0x3f80] * 128
        key[0], key[16] = 0x4400, value
        val = key.copy()
        val[0], val[16] = value, 0xc400
        cases.append(k.Case(hex(value), [k.Entry(0, records=1)], topk=8, hd=128, kv=[[key, val]]))
    # One entire warp reduces to NaN. put_kv must still select the other warp.
    group = [0x4400] + [0x3f80] * 31 + [0x7f81] * 32 + [0x3f80] * 64
    cases.append(k.Case('NaN warp', [k.Entry(0, records=1)], topk=8, hd=128, kv=[[group, group]]))
    for case, got in zip(cases, k.play(exe, [(c, 1) for c in cases])):
        sel, images = case.expected()
        k.need(images[0][-8:] == struct.pack('<ff', 2, 2), 'oracle scale')
        k.need(got[:5] == (k.OK, 1, '', [(1, 256)], sel), case.name + ': launch, guards or selection')
        scales = struct.unpack('<ff', got[5][0][-8:])
        k.need(got[5] == images, f'{case.name}: KV mismatch, K/V scales {scales}, expected (2, 2)')
    print(f'{len(cases)} extend launches: 126 signaling, 128 quiet, 2 finite ties, 1 NaN warp, K/V scales 2, all bytes exact')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repository')
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    k.need(sys.byteorder == 'little', 'requires little-endian host')
    with tempfile.TemporaryDirectory(prefix='float-extrema-') as name:
        tmp = Path(name)
        sources(args.repository, tmp)
        cc = k.compiler(tmp, args.sanitize)
        refusals(cc)
        scalar(tmp, cc)
        extend(tmp, cc)
