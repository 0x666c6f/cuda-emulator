"""Compile the pinned, unchanged K14 source against the local adapter and core."""
import argparse
import hashlib
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import oracle
ROOT = HERE.parents[1]
PIN = 'daa208b9142bcdd594e85aae89a371ba24d63e94'
FILES = {
    'kernels/k14_sample.cu': 'ba718152ecc5c668fb4168a30264bb9f95c86fb86a2ff36efb1708f1679e8f24',
    'kernels/sampler_math.cuh': '144ed3605bd75fb1e99de516cb85954bc2f3ba12cf54cd0f3eeb9dd406d32ade',
    'kernels/common.cuh': '22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0',
    'kernels/spk_l2hint.cuh': '4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35',
    'kernels/argmax.cuh': '6fdefda999b1ac64b70ebae0cbb8457a08d4297c299762ca6e1f5eeb02125bfa',
    'include/sparkplug_cuda.h': 'ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e',
    'include/sparkplug_m2.h': '8c915a54c484ee54d3d300a554426ccceb38d25b698c5c1a05e677eaa18e1f37',
    'shim/rt_internal.h': '1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02',
}
GATES = {'ATOMIC_ADD_U32': 'atomicAdd', 'ENABLE_DDIV_RN': '__ddiv_rn', 'ENABLE_DSUB_RN': '__dsub_rn',
         'ENABLE_DOUBLE_RN': '__dmul_rn', 'LONGLONG_AS_DOUBLE': '__longlong_as_double'}


def require(ok, msg):
    if not ok:
        raise SystemExit(msg)


def run(*cmd, data='', status=0):
    p = subprocess.run(cmd, text=True, input=data, capture_output=True, timeout=90)
    require(p.returncode == status, f'{cmd}: {p.returncode}\n{p.stdout}\n{p.stderr}')
    return p


def check(args, tmp):
    for name, digest in FILES.items():
        raw = subprocess.check_output(['git', '--no-replace-objects', '-C', args.sparkplug, 'show',
                                       f'{PIN}:crates/sparkplug-cuda/{name}'])
        require(hashlib.sha256(raw).hexdigest() == digest, f'pin mismatch: {name}')
        (tmp / name).parent.mkdir(exist_ok=True)
        (tmp / name).write_bytes(raw)
    adapter, core = ROOT / 'adapters/sparkplug', ROOT / 'emu'
    flags = ['g++', '-std=c++17', '-O2', '-fno-fast-math', '-ffp-contract=off', '-fno-strict-aliasing',
             '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-I', adapter, '-I', core, '-I', core / 'include',
             '-I', tmp / 'kernels', '-I', tmp / 'include', '-I', tmp / 'shim']
    if args.sanitize:
        flags.extend(['-fsanitize=undefined', '-fno-sanitize-recover=all'])
    probe = HERE / 'probe.cpp'
    switches = ['-DSPARKPLUG_EMU_' + s for s in GATES]
    for omit, name in list(zip(switches, GATES.values())) + [('FSub', '__fsub_rn'), ('attribute', '__noinline__')]:
        opts = [s for s in switches if s != omit]
        if omit in ('FSub', 'attribute'):
            opts.append('-DOMIT_' + omit.upper())
        err = run(*flags, *opts, '-fsyntax-only', probe, status=1).stderr
        require(any('error:' in line and name in line for line in err.splitlines()), err)
    print('8 source hashes, 7 expected missing-name refusals')
    objects = []
    for src in (core / 'api.cpp', core / 'cuda_emu.cpp', adapter / 'runtime.cpp'):
        obj = tmp / (src.stem + '.o')
        run(*flags, '-c', src, '-o', obj)
        objects.append(obj)
    exe = tmp / 'probe'

    def build():
        run(*flags, *switches, probe, *objects, '-Wl,--no-undefined', '-o', exe)

    def evaluate(mode, cases):
        p = run(exe, mode, data=f'{len(cases)}\n' + '\n'.join(cases) + '\n')
        require(not p.stderr, p.stderr)
        if mode == 'draw':
            return [tuple(map(int, row.split())) for row in p.stdout.splitlines()]
        return [int(row, 16) for row in p.stdout.splitlines()]

    def compare(mode, cases, expected):
        got = evaluate(mode, cases)
        require(len(got) == len(expected), f'{mode} count {len(got)} != {len(expected)}')
        for i, (x, y) in enumerate(zip(got, expected)):
            require(x == y, f'{mode} {i}: got {x}, expected {y}')
        print(mode, len(got), 'exact matches')

    build()
    for x, word in oracle.PINNED:
        require(oracle.exp_bits(oracle.Q(x)) == word, f'oracle mismatch at {x}')
    require(oracle.philox(0, 0, 0) == (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8), 'Philox KAT')
    exp = [x for x, _ in oracle.PINNED]
    for bound in (-745.1332191019412, 709.782712893384):
        exp.extend(oracle.value(oracle.bits(bound) + i) for i in (-1, 0, 1))
    exp_cases = [f'{oracle.bits(x):x}' for x in exp]
    compare('exp', exp_cases, [oracle.exp_bits(oracle.Q(x)) for x in exp])
    rows, expected, wrong = oracle.weights()
    compare('weights', rows, expected)
    diff = [i for i, (x, y) in enumerate(zip(expected, wrong)) if x != y]
    require(len(diff) == 85 and diff[0] == 22, 'lost the FP32 order counterexample')
    print(f'subtract first: {len(diff)} mismatches, word 22 {wrong[22]:016x} vs {expected[22]:016x}')
    cases = oracle.draws()
    tape = ['%d %d %d' % c for c in cases]
    answers = [oracle.draw(*c) for c in cases]
    require({y[0] for c, y in zip(cases, answers) if c[0] == 5} == {2, 5, 9}, 'coupling branches')
    compare('draw', tape, answers)
    print('capacity (token, guard, flags)', answers[:2])
    print('coupled (accept, left residual, right residual)',
          [sum(c[0] == 5 and y[0] == token for c, y in zip(cases, answers)) for token in (2, 5, 9)])
    invalid = run(exe, 'invalid')
    require(not invalid.stderr and invalid.stdout == 'sample_weights: null buffers, no logits or temperature <= 0\n',
            'temperature rejection')
    for mode, data, why in [('ptx', '', 'an instruction the emulator does not have'),
                            ('draw', '1\n6 3 2\n', 'double RN requires finite operands')]:
        p = run(exe, mode, data=data, status=-signal.SIGABRT)
        require(p.stderr == f'cuda_emu: {why} (block 0.0.0, thread 0, warp 0, lane 0)\n', p.stderr)
    print('temperature rejected, unsupported PTX and nonfinite draft aborted')
    if not args.mutate:
        return
    # Only negative controls use edited copies of the input. Require the exact predicted failure.
    def fault(file, old, new, mode, case, good, bad):
        path = tmp / 'kernels' / file
        raw = path.read_bytes()
        require(raw.count(old) == 1 and bad != good, file)
        try:
            path.write_bytes(raw.replace(old, new))
            build()
            require(evaluate(mode, [case]) == [bad], f'missed {old!r}')
            print(f'caught {old!r}: {bad} vs {good}')
        finally:
            path.write_bytes(raw)

    fault('sampler_math.cuh', b'0x3DEA39EF35793C76ll', b'0ll', 'exp', exp_cases[0],
          oracle.PINNED[0][1], oracle.exp_bits(oracle.Q(-1), low=0))
    i = cases.index((5, 3, 2))
    fault('k14_sample.cu', b'position, SPK_STREAM_RESIDUAL)', b'position, SPK_STREAM_ACCEPT)',
          'draw', tape[i], answers[i], oracle.draw(*cases[i], residual_stream=1))


if __name__ == '__main__':
    os.environ['LC_ALL'] = 'C'
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    parser = argparse.ArgumentParser()
    parser.add_argument('sparkplug', type=Path)
    parser.add_argument('--mutate', action='store_true')
    parser.add_argument('--sanitize', action='store_true')
    with tempfile.TemporaryDirectory() as work:
        check(parser.parse_args(), Path(work))
