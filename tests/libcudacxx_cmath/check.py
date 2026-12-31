# SPDX-License-Identifier: Apache-2.0
"""The functions of <cuda/std/cmath> and cuda::std::complex<float> in a kernel, against a GB10. README.md says what each part holds.

check.py header CXX OPT LIBRARY              with stand_in/ in the place of libcu++, subnormals kept and -ftz=true
check.py faults CXX OPT LIBRARY              the same, with changes of the emulator that must show
check.py installed CXX OPT BUILD CONFIG      the same, from the package of a build that was moved
check.py replay CXX OPT LIBRARY CCCL         all functions, with a toolkit's own libcu++"""
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-w', '-DCUDA_EMU_ENABLE_TEXTURES', '-DCUDA_EMU_ENABLE_HALF_CLASSES', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off',
         '-pthread', '-include', 'nvcc.h', '-include', 'cccl.h']
MODES = {'keep': [], 'ftz': ['-DCUDA_EMU_FTZ']}

# FP64 functions that the emulator still takes from the host's C library. They are not the GB10's: a function leaves this list when device_math.h has it.
HOST = {f'fp64_{n}' for n in ('cbrt exp exp2 expm1 log log2 log10 log1p sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh erf erfc lgamma tgamma pow atan2 hypot remquo').split()}
# Every bit but those of a NaN that comes from a NaN or from an operation without an answer: FP64 functions, and libcu++'s own code, whose operators the host's compiler makes.
FP64_NAN = {f'fp64_{n}' for n in 'sqrt fabs abs fmod remainder fdim fmax fmin nextafter copysign fma hypot3 lerp'.split()}


def own_code(name):
    return name.startswith('complex_') or name in ('hypot3', 'lerp')


def read(text):
    return {line.split()[0]: line.split()[1:] for line in text.splitlines()}


WANT = {mode: read('\n'.join(line.split(' ', 1)[1] for line in (HERE / 'gb10.txt').read_text().splitlines() if line.startswith(mode + ' '))) for mode in MODES}


def judge(mode, got):
    """The functions that are held to the GB10 and miss it, and the number of those held to all bits and to all but NaNs."""
    missed, count = set(), [0, 0]
    for name, digests in got.items():
        if name in HOST or (mode == 'ftz' and own_code(name)):  # an operator of the host's compiler keeps subnormal numbers
            continue
        part = 1 if name in FP64_NAN or own_code(name) else 0
        count[part] += 1
        if digests[part] != WANT[mode][name][part]:
            missed.add(name)
    return missed, count


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=500, **more)


def program(out, emu, mode, library, inside='stand_in'):
    cxx, opt = sys.argv[2:4]
    run(cxx, *FLAGS, *MODES[mode], f'-O{opt}', '-DCMATH_STAND_IN', f'-I{emu}', f'-I{emu / "include"}', '-isystem', HERE / inside, '-x', 'c++', HERE / 'math.cu', '-x', 'none', library, '-ldl', '-latomic',
        '-o', out, check=True)
    return run(out, capture_output=True, text=True)


def answers(done, functions):
    assert done.returncode == 0, done.stderr[-500:]
    got = read(done.stdout)
    assert len(got) == functions and got.keys() <= WANT['keep'].keys(), (len(got), functions)
    return got


def hold(mode, got):
    missed, (all_bits, but_nans) = judge(mode, got)
    assert not missed, (mode, sorted(missed))
    host = len(HOST & got.keys())
    return f'{mode}: {all_bits} functions with every bit of a GB10, {but_nans} with every bit but those of NaNs, {host} of FP64 from the C library and not held'


def header(work, emu=ROOT / 'emu', library=None):
    library = library or Path(sys.argv[4]).resolve()
    with ThreadPoolExecutor(2) as pool:
        print(*pool.map(lambda mode: hold(mode, answers(program(work / mode, emu, mode, library), 104)), MODES), sep='\n')


PROLOGUE, MATH = 'include/cuda/std/__cccl/prologue.h', 'include/cuda/std/__cccl/libcu_math.h'
KERNEL = '__builtin_is_constant_evaluated() || !emu::cccl::in_kernel()'
FAULTS = {  # changes of the emulator, and what must miss the GB10 then: exactly these, at least so many, or the end of the program
    'expf of the host': ([(PROLOGUE, '#define __builtin_expf(...)', '#define __builtin_unused(...)')], {'exp'}),
    'the sequences of CUDA 13.0': ([(MATH, 'Functions::expm1<13050>', 'Functions::expm1<13000>'), (MATH, 'Functions::erf<13050>', 'Functions::erf<13000>')], {'expm1', 'erf'}),
    'the host in kernels': ([(MATH, KERNEL, 'true')], 45),
    'kernels on the host': ([(MATH, KERNEL, '__builtin_is_constant_evaluated()')], 'a function on the host has not the value of the C library'),
}


def faults(work):
    def one(item):
        i, (what, (changes, want)) = item
        emu = work / f'emu{i}'
        shutil.copytree(ROOT / 'emu', emu)
        for file, old, new in changes:
            text = (emu / file).read_text()
            assert text.count(old) == 1, (file, old, text.count(old))
            (emu / file).write_text(text.replace(old, new))
        done = program(work / f'program{i}', emu, 'keep', Path(sys.argv[4]).resolve())
        if isinstance(want, str):
            assert done.returncode == 1 and want in done.stderr, (what, done.returncode, done.stderr[-300:])
            return f'{what}: refused'
        missed, _ = judge('keep', answers(done, 104))
        assert missed == want if isinstance(want, set) else len(missed) >= want, (what, sorted(missed))
        return f'{what}: {len(missed)} functions miss'
    with ThreadPoolExecutor(2) as pool:
        print(*pool.map(one, enumerate(FAULTS.items())), sep='\n')


def installed(work):
    build, config = sys.argv[4:]
    run('cmake', '--install', build, '--config', config, '--prefix', work / 'first', check=True, stdout=subprocess.DEVNULL)
    (work / 'first').rename(work / 'moved')
    found = list((work / 'moved').rglob('libcuda_emulator_sim.a'))
    assert len(found) == 1, found
    header(work, work / 'moved/include/cuda-emulator', found[0])


def replay(work):
    cxx, opt, library, cccl = sys.argv[2:]
    emu = [f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}']

    def one(mode):  # by the steps of docs/CCCL.md
        at = work / mode
        run(cxx, *FLAGS, *MODES[mode], *emu, '-isystem', cccl, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / 'math.cu', '-o', f'{at}.in.ii', check=True)
        run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', f'{at}.in.ii', '-o', f'{at}.ii', check=True, stdout=subprocess.DEVNULL)
        run(cxx, *FLAGS[:FLAGS.index('-include')], f'-O{opt}', '-c', f'{at}.ii', '-o', f'{at}.o', check=True)
        names = run(sys.executable, '-IB', ROOT / 'tools/shared_memory.py', f'{at}.o', stdout=subprocess.PIPE, text=True, check=True).stdout.split()
        run(cxx, '-pthread', *names, f'{at}.o', Path(library).resolve(), '-ldl', '-latomic', '-o', at, check=True)
        return hold(mode, answers(run(at, capture_output=True, text=True), 141))
    with ThreadPoolExecutor(2) as pool:
        print(*pool.map(one, MODES), sep='\n')


if __name__ == '__main__':
    parts = {'header': (header, 5), 'faults': (faults, 5), 'installed': (installed, 6), 'replay': (replay, 6)}
    if len(sys.argv) < 2 or sys.argv[1] not in parts or len(sys.argv) != parts[sys.argv[1]][1]:
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory() as folder:
        parts[sys.argv[1]][0](Path(folder))
