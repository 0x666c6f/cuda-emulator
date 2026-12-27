# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the Sparkplug adapter's opt-in K11 fmaxf through the original wrapper."""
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
WRAPPER = 'prototypes/hosttest/emu/k11_emu.cpp'
WRAPPER_SHA = '2b892cd2bd77054e3b9fbc2a08a19a09a0e763db03550721623e9a451773bf9e'
FLAG = '-DSPARKPLUG_EMU_K11_FMAXF'
NANS = [sign | 0x7f80 | payload for sign in (0, 0x8000) for payload in range(1, 128)]
PAIR = struct.Struct('<II')


def sources(repo, tmp):
    k.need(k.PIN == PIN, 'K11 pin changed')
    files = k.sources(repo)
    w = k.run('git', '--no-replace-objects', '-C', repo, 'show', f'{PIN}:{k.CRATE}{WRAPPER}')
    k.need(w.returncode == 0 and hashlib.sha256(w.stdout).hexdigest() == WRAPPER_SHA, 'wrapper pin mismatch')
    k.need('fminf(' not in files[k.K11], 'review new K11 minimum sites')
    # Preserve the wrapper's relative kernel path. No sibling cuda_emu.h in this temporary tree.
    for path, data in [(WRAPPER, w.stdout)] + [(n, v.encode()) for n, v in files.items()]:
        (tmp / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp / path).write_bytes(data)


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
        return 0x7fffffff if nan_a and nan_b else b if nan_a else a
    x, y = struct.unpack('<ff', PAIR.pack(a, b))
    if x == y == 0:
        return a & b
    return a if x >= y else b


def refusals(cc):
    for option in ('-ffast-math', '-ffinite-math-only'):
        p = k.run(*cc, FLAG, option, '-x', 'c++', '-fsyntax-only', '-', data=b'#include "cuda_emu.h"\n')
        k.need(p.returncode != 0 and b'K11 fmaxf requires NaNs and signed zeros' in p.stderr,
               f'expected rejection of {option}')
    print('fast-math and finite-only builds refused')


def scalar(exe):
    data = b''.join(PAIR.pack(*ab) for ab in pairs())
    p = k.run(exe, 'pairs', data=data)
    k.need(p.returncode == 0 and not p.stderr and len(p.stdout) * 2 == len(data), 'scalar output')
    for (a, b), (got,) in zip(PAIR.iter_unpack(data), struct.iter_unpack('<I', p.stdout)):
        want = oracle(a, b)
        k.need(got == want, f'{a:08x}, {b:08x}: max {got:08x}, expected {want:08x}')
    print(f'{len(data) // PAIR.size} ordered pairs exact')


def inputs():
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
    return cases


def extend(exe, cases):
    data = b''.join(struct.pack('<512H', *c.qkv) for c in cases)
    p = k.run(exe, data=data)
    k.need(p.returncode == 0 and not p.stderr, f'wrapper exit {p.returncode} {p.stderr[:200]}')
    stride = 264 + 4 * (8 + k.EXTRA)
    k.need(len(p.stdout) == stride * len(cases), 'wrong output size')
    for i, c in enumerate(cases):
        sel, images = c.expected()
        k.need(images[0][-8:] == struct.pack('<ff', 2, 2), 'oracle scale')
        got = p.stdout[i * stride:(i + 1) * stride]
        k.need(got == images[0] + sel, f'{c.name} KV or selection mismatch, scales {struct.unpack_from("<ff", got, 256)}')


def build(cc, *args):
    p = k.run(*cc, *args)
    k.need(p.returncode == 0, p.stderr.decode()[-3000:])


def mutations(tmp, cc, objects, driver, cases):
    # Only the disposable adapter changes. Keep both consumer files byte-identical.
    adapter = tmp / 'adapters/sparkplug'
    adapter.mkdir(parents=True)
    (tmp / 'emu').symlink_to(k.CORE, target_is_directory=True)
    original = (k.ADAPTER / 'cuda_emu.h').read_text()
    exe = tmp / 'mutant'

    def inject(at, code):
        k.need(original.count(at) == 1, 'mutation anchor')
        (adapter / 'cuda_emu.h').write_text(original.replace(at, code + at))
        build([cc[0], f'-I{adapter}', *cc[1:]], FLAG, tmp / WRAPPER, driver, *objects, '-o', exe)

    inject('if (nan_a) return',
           'if ((nan_a && !(a & 0x400000u)) || (nan_b && !(b & 0x400000u))) return bits<float>(kNan);\n  ')
    # Both lanes lose 512, then recover 1 at the next XOR step.
    for c in (cases[0], cases[127]):
        sel, _ = c.expected()
        expected = bytes(k.code(v, -8) for row in c.kv[0] for v in row) + struct.pack('<ff', 2**-8, 2**-8)
        p = k.run(exe, data=struct.pack('<512H', *c.qkv))
        k.need(p.returncode == 0 and not p.stderr and p.stdout == expected + sel, 'sNaN fault prediction')
    extend(exe, [cases[63], cases[190]])  # Both quiet controls still pass.
    inject('return key(a)', 'if (((a | b) & 0x7fffffffu) == 0) return x;\n  ')
    p = k.run(exe, 'pairs', data=PAIR.pack(0x80000000, 0))
    k.need(p.returncode == 0 and not p.stderr and p.stdout == struct.pack('<I', 0x80000000), 'zero fault')
    print('2 adapter faults detected: lost numeric neighbor and wrong zero sign')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('repository')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--mutate', action='store_true')
    args = parser.parse_args()
    k.need(sys.byteorder == 'little', 'requires little-endian host')
    with tempfile.TemporaryDirectory(prefix='k11-fmax-') as name:
        tmp = Path(name)
        sources(args.repository, tmp)
        cc = k.compiler(tmp, args.sanitize)
        refusals(cc)
        driver = HERE / 'probe.cpp'
        build(cc, '-fsyntax-only', driver)  # No opt-in: host max and min.
        objects = []
        for source in (k.CORE / 'api.cpp', k.CORE / 'cuda_emu.cpp', k.ADAPTER / 'runtime.cpp'):
            obj = tmp / (source.stem + '.o')
            build(cc, '-c', source, '-o', obj)
            objects.append(obj)
        exe = tmp / 'probe'
        build(cc, FLAG, tmp / WRAPPER, driver, *objects, '-Wl,--no-undefined', '-o', exe)
        scalar(exe)
        cases = inputs()
        extend(exe, cases)
        print('k11_emu_index: 126 signaling, 128 quiet, 2 ties, 1 NaN warp, scales 2, all bytes exact')
        if args.mutate:
            mutations(tmp, cc, objects, driver, cases)


if __name__ == '__main__':
    main()
