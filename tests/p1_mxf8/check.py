"""Run only the two p1_mxf8 conversion probes. See README.md."""
from bisect import bisect_left
import hashlib
import math
import os
from pathlib import Path
import resource
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACK = ROOT / 'tests/k04_e4m3/e4m3_pack.h'
HEAD = 'daa208b9142bcdd594e85aae89a371ba24d63e94'
PINS = {
    'include/sparkplug_cuda.h': 'ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e',
    'shim/rt_internal.h': '1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02',
    'kernels/common.cuh': '22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0',
    'kernels/spk_l2hint.cuh': '4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35',
    'prototypes/build.sh': '6c4798baf7dbf1ca352c801ba3e61651ac5bda51bebe43c316f2b258f941e7b3',
    'prototypes/bench/bench.cu': '61adaa8223c592a71f3dcbfece156f8617971c8d6b7e3ad347b32f252680f552',
    'prototypes/bench/mxf8.cuh': '851c49a310c91fb4143a56596f3acd193002b737083fb07b7e77454f8e67d010',
    'prototypes/p1_mxf8/mxf8.cuh': 'b8dbbddb5c3b13dbd07d8b4413b335f4c7b7a8711cab88fb4f37be4aae6304d1',
    'prototypes/p1_mxf8/p1_linear.h': '0242b595816718f889e1c32e278c3b2f989636427948657f51fe2f2668316341',
    'prototypes/p1_mxf8/p1_linear.cu': '5d98bae847297f8b1f97d697ffb5e3cffb0a243a6cef32021b34d3caeabf494a',
}
MASK = (1 << 64) - 1
LEVELS = [(i if i < 8 else 8 + i % 8) * 2.0**(max(1, i // 8) - 10) for i in range(127)]
MID = [(a + b) / 2 for a, b in zip(LEVELS, LEVELS[1:])]
GUARD = b'\xa5' * 64


def sha(b):
    return hashlib.sha256(b).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def mix(i):
    x = (i + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def bits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def value(u):
    return struct.unpack('<f', struct.pack('<I', u))[0]


def inputs():
    # Mirror the pinned benchmark's input distribution, including FP32 neighbors.
    v = []
    for lo, hi in zip(LEVELS, LEVELS[1:] + [512]):
        a, b = bits(lo), bits((lo + hi) / 2)
        for u in (a, b, b - 1, b + 1, max(a - 1, 0), a + 1):
            v.extend((u, u | (1 << 31)))
    for f in (0, 448, 449, 1e4, 1e30, 1e-10, 1e-30):
        v.extend((bits(f), bits(-float(f))))
    v.extend(bits(math.ldexp(mix(i) % 2000001 / 1e6 - 1, mix(i ^ 0xe4) % 24 - 13))
             for i in range(100000))
    x = []
    for i in range(96 * 448):
        row, hb = i // 448, mix(i // 32 ^ 0xb10c)
        if hb % 16 == 0 or row == 7:
            x.append(0)
            continue
        exponent = mix(row ^ 0x70ff) % 43 - 30 - (hb % 24 if row % 3 else 0)
        u = ((mix(2*i) >> 11) + 1) / 2**53
        t = (mix(2*i+1) >> 11) / 2**53
        z = value(bits(math.sqrt(-2 * math.log(u)) * math.cos(math.tau * t)))
        word = bits(math.ldexp(z, exponent))
        upper, lower = divmod(word, 65536)
        x.append(upper + (lower > 32768 or (lower == 32768 and upper % 2)))
    x[5*448+7], x[9*448+430] = 0x7f80, 0x7fc1
    return v, x


def encode(f, away=False):
    # Binary search exact dyadic midpoints rather than shifting a significand.
    a = abs(f)
    check(math.isfinite(a), 'unexpected nonfinite')
    n = bisect_left(MID, a)
    if n < len(MID) and MID[n] == a and (away or n % 2):
        n += 1
    return n + (128 if math.copysign(1, f) < 0 else 0)


def quant(x):
    out = bytearray()
    for r in range(96):
        row = [value(w << 16) for w in x[r*448:(r+1)*448]]
        if all(map(math.isfinite, row)):
            peak = max(map(abs, row))
            s = next(i for i in range(1, 255) if peak <= math.ldexp(448, i - 127))
            codes = [encode(math.ldexp(f, 127 - s)) for f in row]
        else:
            check(r in (5, 9), 'exceptional row')
            s, codes = 255, [0] * 448  # placeholders, excluded from comparison
        for base in range(0, 448, 32):
            for lane in range(4):
                out.extend(codes[base + 2*lane + j] for j in (0, 1, 8, 9, 16, 17, 24, 25))
        out.extend([s] + [0]*15)
    return bytes(out)


def project(raw):
    check(len(raw) == 96 * 464, 'output length')
    return bytes(b for i, b in enumerate(raw) if i // 464 not in (5, 9) or i % 464 >= 448)


def delta(a, b):
    check(len(a) == len(b), 'truncated output')
    return sum(x != y for x, y in zip(a, b))


def oracle():
    v, x = inputs()
    data = struct.pack('<101538I43008H', *v, *x)
    ref = bytes(encode(value(u)) for u in v)
    tie = bytes(encode(value(u), True) for u in v)
    q = quant(x)
    flipped = bytes(q[i ^ 4] if i % 464 < 448 else b for i, b in enumerate(q))
    expected = dict(inputs=data, pairs=ref, away=tie, quant=project(q), permuted=project(flipped))
    counts = dict(ties=delta(ref, tie), layout=delta(project(q), project(flipped)))
    check(min(counts.values()) > 0 and all(any(b) for b in expected.values()), 'vacuous')
    print('oracle', {k: (len(b), sha(b)) for k, b in expected.items()}, counts, flush=True)
    return expected


def stage(repo, d):
    check(sha(PACK.read_bytes()) == '5e9ec268609e48b6b22d70db5dff7e5a75bfaa43056ae27cec660bb5e14ba197',
          'finite pack dependency')
    for path, digest in PINS.items():
        b = subprocess.check_output(['git', '-C', repo, 'show', HEAD + ':crates/sparkplug-cuda/' + path],
                                    timeout=10)
        check(sha(b) == digest, path)
        (d / path).parent.mkdir(parents=True, exist_ok=True)
        (d / path).write_bytes(b)

    def cut(path, *spans):
        lines = (d / 'prototypes' / path).read_bytes().splitlines(keepends=True)
        return b''.join(b''.join(lines[a-1:b]) for a, b in spans)

    bench = 'bench/mxf8.cuh'
    linear = 'p1_mxf8/p1_linear.cu'
    (d / 'inputs.inc').write_bytes(
        cut('bench/bench.cu', (79, 84), (121, 125), (132, 135)) + cut(bench, (92, 95))
        + b'std::vector<float> floats(){\n' + cut(bench, (253, 260)) + b'return v; }\n'
        + b'std::vector<uint16_t> rows96(){\n' + cut(bench, (275, 282)) + b'return x; }\n')
    (d / 'kernels.inc').write_bytes(cut(bench, (189, 192)) + cut(linear, (35, 82)))
    (d / 'launcher.inc').write_bytes(cut(linear, (392, 401)))
    for f in (PACK, d / 'kernels.inc'):
        old, new = (('&& (q & 1u)', '&& true') if f == PACK else
                    ('+ at] = c |', '+ (at ^ 1u)] = c |'))
        src = f.read_text()
        check(src.count(old) == 1, old)
        path = d / ('away' if f == PACK else 'permuted')
        path.mkdir()
        (path / f.name).write_text(src.replace(old, new))
    print('staged', {str(f.relative_to(d)): sha(f.read_bytes()) for f in sorted(d.rglob('*'))
                     if f.is_file() and str(f.relative_to(d)) not in PINS}, flush=True)


def exercise(d, expected):
    def build(name):
        includes = [d / name, d, d / 'kernels', d / 'shim', d / 'include', d / 'prototypes/p1_mxf8',
                    'adapters/sparkplug', 'emu', 'emu/include', PACK.parent]
        cmd = ['g++', '-std=c++17', '-O2', '-Wno-attributes', '-fno-strict-aliasing',
               '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-ffp-contract=off', '-DSPK_L2HINT_K03=0',
               *['-I' + str(i) for i in includes], str(HERE / 'probe.cpp'), 'emu/api.cpp',
               'emu/cuda_emu.cpp', 'adapters/sparkplug/runtime.cpp', '-o', str(d / (name + '.bin'))]
        print('build', *cmd, flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT, timeout=90)

    def run(mode, name='clean', reverse=False):
        order, seed = ('descending', '17') if reverse else ('ascending', '1')
        p = subprocess.run([d / (name + '.bin'), mode, seed], timeout=30, capture_output=True,
                           env=dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER=order))
        raw = p.stdout
        print(name, mode, order, seed, p.returncode, len(raw), sha(raw), p.stderr.decode()[:300], flush=True)
        if mode == 'strict':
            reason = b'unresolved sign row 9' if reverse else b'unresolved sign row 5'
            check(p.returncode == -signal.SIGABRT and reason in p.stderr and not raw, 'strict refusal')
            return
        check(p.returncode == 0 and not p.stderr, mode)
        if mode == 'invalid':
            check(not raw, 'unexpected invalid output')
            return
        if mode == 'inputs':
            check(raw == expected['inputs'], 'benchmark generator drift')
            return
        check(raw[:64] == raw[-64:] == GUARD, 'canary')
        body = raw[64:-64]
        key = 'pairs' if mode == 'pairs' else 'quant'
        actual = body if key == 'pairs' else project(body)
        diff = delta(expected[key], actual)
        print('gate', key, len(actual), sha(actual), 'different', diff)
        check(actual == expected[key if name == 'clean' else name], 'unpredicted bytes')
        check((diff == 0) == (name == 'clean'), 'fault missed')
        return body

    build('clean')
    run('inputs')
    run('invalid')
    for reverse in (False, True):
        run('pairs', reverse=reverse)
        run('strict', reverse=reverse)
        variants = [run(str(mask), reverse=reverse) for mask in range(4)]
        # Only the injected sign bits can vary, and both must reach the output.
        for mask, v in enumerate(variants):
            changes = {i: a ^ b for i, (a, b) in enumerate(zip(variants[0], v)) if a != b}
            positions = [5*464+25, 9*464+416+26]
            check(changes == {pos: 128 for j, pos in enumerate(positions) if mask & (1 << j)},
                  'sign propagation')
    build('away')
    run('pairs', 'away')
    build('permuted')
    run('0', 'permuted')
    print('PASS S1 CPU conversions only')


if __name__ == '__main__':
    check(sys.byteorder == 'little' and sys.argv[2:] in ([], ['--freeze']), 'usage or byte order')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as tmp:
        stage(sys.argv[1], Path(tmp))
        expected = oracle()
        if not sys.argv[2:]:
            exercise(Path(tmp), expected)
