# SPDX-License-Identifier: Apache-2.0
"""Launches with <<<...>>> in unchanged source, against a GB10. README.md says what each part holds.

check.py replay|faults|refused CXX OPT LIBRARY"""
import os
import resource
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-w', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread']
WANT = (HERE / 'gb10.txt').read_text().splitlines()
TILES, NESTED = 'tiles 434ca985, error 0', 'nested c7b60da9, error 0'  # the lines that tiles.cu and nested.cu print there


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=300, **more)


def build(work, source, standard=17, change=None, ptx=False, quiet=False):
    """The steps of docs/LAUNCH_SYNTAX.md, with a change of the emulator, or with the translation of inline PTX behind"""
    cxx, opt, library = sys.argv[2:]
    work.mkdir()
    root = ROOT
    if change:
        root = work / 'changed'
        shutil.copytree(ROOT / 'emu', root / 'emu')
        shutil.copytree(ROOT / 'tools', root / 'tools')
        file, old, new = change
        text = (root / file).read_text()
        assert text.count(old) == 1, (file, old, text.count(old))
        (root / file).write_text(text.replace(old, new))
    flags = [f'-std=c++{standard}', *FLAGS, *(['-DCUDA_EMU_ENABLE_HALF_CLASSES'] if standard == 20 else []), f'-I{root / "emu"}', f'-I{root / "emu/include"}']
    run(cxx, *flags, '-include', 'nvcc.h', '-include', 'launch_syntax.h', *(['-include', 'ptx_traps.h', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX'] if ptx else []), '-x', 'c++', '-E', source, '-o', work / 'in.ii', check=True)
    run(sys.executable, '-IB', root / 'tools/launch_syntax.py', work / 'in.ii', '-o', work / 'out.ii', check=True, stdout=subprocess.DEVNULL)
    if ptx:
        (work / 'out.ii').rename(work / 'asm.ii')
        run(sys.executable, '-IB', root / 'tools/inline_ptx.py', work / 'asm.ii', '-o', work / 'out.ii', check=True, stdout=subprocess.DEVNULL)
    run(cxx, *flags, f'-O{opt}', '-c', work / 'out.ii', '-o', work / 'one.o', check=True, stderr=subprocess.DEVNULL if quiet else None)
    names = run(sys.executable, '-IB', root / 'tools/shared_memory.py', work / 'one.o', stdout=subprocess.PIPE, text=True, check=True).stdout.split()
    run(cxx, '-pthread', *names, work / 'one.o', Path(library).resolve(), '-o', work / 'program', check=True)
    return work / 'program'


def lines(program, order='ascending'):
    done = run(program, capture_output=True, text=True, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order})
    return done, done.stdout.splitlines()


def replay(work):
    def one(name, source, want, **how):
        program = build(work / name, HERE / source, **how)
        for order in ('ascending', 'descending'):
            done, got = lines(program, order)
            assert done.returncode == 0 and got == want, (name, order, done.returncode, done.stderr[-500:], [x for x in zip(want, got) if x[0] != x[1]])
    with ThreadPoolExecutor(3) as pool:
        for job in [pool.submit(one, 'plain', 'program.cu', WANT), pool.submit(one, 'ptx', 'program.cu', WANT, ptx=True), pool.submit(one, 'tiles', 'tiles.cu', [TILES], standard=20), pool.submit(one, 'nested', 'nested.cu', [NESTED])]:
            job.result()
    print(f'{len(WANT)} lines of a GB10, also with the translation of inline PTX behind, launches of tiles and launches from kernels')


HEADER = 'emu/launch_syntax.h'
FAULTS = {  # changes of the emulator, and lines that must differ
    'arguments as they are given': ((HEADER, 'if constexpr (std::is_invocable_v<Kernel, int>) return', 'if constexpr (false) return'), None),
    'more threads than a block has': (('emu/kernel_types.h', 'block.x * block.y * block.z <= 1024', 'block.x * block.y * block.z <= 2048'), {'too many in two dimensions'}),
    'an error that nobody hears of': ((HEADER, 'if (!how.fits() || !may) return void(rt::record_error(cudaErrorInvalidValue));', 'if (!how.fits() || !may) return;'), {'no blocks', 'too much shared memory', 'and its memory'}),
    'block and grid the other way': ((HEADER, 'stream = nullptr) : grid(grid), block(block)', 'stream = nullptr) : grid(block), block(grid)'), {'a function', 'three dimensions'}),
}


def faults(work):
    def one(item):
        i, (what, (change, cases)) = item
        if cases is None:  # a null pointer that is written as 0 then has no type to become
            try:
                build(work / str(i), HERE / 'program.cu', change=change, quiet=True)
            except subprocess.CalledProcessError:
                return f'{what}: does not compile'
            raise AssertionError(what)
        done, got = lines(build(work / str(i), HERE / 'program.cu', change=change))
        differ = {line.split(':')[0] for line in WANT if line not in got}
        assert cases <= differ and len(differ) < len(WANT), (what, differ, done.stderr[-300:])
        return f'{what}: {len(differ)} of {len(WANT)} lines differ'
    with ThreadPoolExecutor(3) as pool:
        print(*pool.map(one, enumerate(FAULTS.items())), sep='\n')


REFUSED = {  # source, and what the tool says about it
    'void f() { k<<<1, 32>>(p); }': '<<< without >>>( behind it',
    'void f() { k<<<1, 32>>>; }': '<<< without >>>( behind it',
    'void f() { return <<<1, 32>>>(p); }': 'no kernel in front of <<<',
    'void f() { k<<<1, 32>>>(p; }': 'brackets that do not match',
    'void f() { k<<<>>>(p); }': 'a launch without a grid',
}


def refused(work):
    tool = [sys.executable, '-IB', ROOT / 'tools/launch_syntax.py']
    mark = 'using cuda_emu_launch_syntax_here = int;\n'
    for i, (source, words) in enumerate(REFUSED.items()):
        file = work / f'{i}.ii'
        file.write_text(f'{mark}# 40 "some file.cu"\n\n{source}\n')
        done = run(*tool, file, '-o', work / 'none', capture_output=True, text=True)
        assert done.returncode == 1 and f'some file.cu:41: {words}' in done.stderr and not (work / 'none').exists(), (source, done.stderr)
    (work / 'bare.ii').write_text('void f() { k<<<1, 32>>>(p); }')
    done = run(*tool, work / 'bare.ii', '-o', work / 'none', capture_output=True, text=True)
    assert done.returncode == 1 and 'launch_syntax.h is not in the source' in done.stderr, done.stderr
    source = mark + 'auto a = "k<<<1>>>(2)", b = R"x(k<<<1>>>(2))x"; int c = \'"\', d = 1 << 2 >> 1;\n'
    (work / 'text.ii').write_text(source)
    run(*tool, work / 'text.ii', '-o', work / 'same.ii', check=True, stdout=subprocess.DEVNULL)
    assert (work / 'same.ii').read_text() == (work / 'text.ii').read_text()
    print(f'{len(REFUSED) + 1} sources are refused with their place, and text stays')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='launch-syntax-') as folder:
        {'replay': replay, 'faults': faults, 'refused': refused}[sys.argv[1]](Path(folder))
