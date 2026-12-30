"""Blocks of any shape against a GB10. README.md says what is compared.

check.py replay|races|faults CXX OPT LIBRARY…
check.py digests FILE      the lines of gb10.txt from what shapes wrote there"""
import hashlib
import os
import resource
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-ffp-contract=off', '-fno-extern-tls-init', '-pthread', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}']
ORDERS = [('ascending', 'ascending'), ('descending', 'descending'), ('seeded:3', 'seeded:5'), ('seeded:4', 'interleaved:6')]  # of the blocks and of the warps


def run(*cmd, **more):
    subprocess.run([str(c) for c in cmd], timeout=400, check=True, **more)


def digests(data):
    """One line for each shape: 64 bytes with it and a length, then the bytes."""
    out, at = {}, 0
    while at < len(data):
        name, length = data[at:at + 64].rstrip(b'\0').decode().rsplit(' ', 1)
        at += 64 + int(length)
        out[name] = hashlib.sha256(data[at - int(length):at]).hexdigest()[:32]
    return out


def build(work, *first, flags=()):
    cxx, opt, *libraries = sys.argv[2:]
    run(cxx, *FLAGS, *flags, f'-O{opt}', '-include', 'nvcc.h', '-x', 'c++', '-c', HERE / 'shapes.cu', '-o', work / 'shapes.o')
    run(cxx, '-pthread', work / 'shapes.o', *first, *(Path(x).resolve() for x in libraries), '-ldl', '-o', work / 'shapes')
    return work / 'shapes'


def wrong(program, blocks='ascending', warps='ascending', *more):
    out = program.with_name('out')
    run(program, out, *more, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': blocks, 'CUDA_EMU_WARP_ORDER': warps})
    got, want = digests(out.read_bytes()), dict(x.split()[::-1] for x in (HERE / 'gb10.txt').read_text().splitlines())
    assert got.keys() == want.keys()
    return {x for x in want if got[x] != want[x]}


def replay(work, *first, flags=()):
    program = build(work, *first, flags=flags)
    for order in ORDERS:
        bad = wrong(program, *order)
        assert not bad, (order, bad)
    bad = wrong(program, 'ascending', 'ascending', 'together')
    assert not bad, ('together', bad)
    print(f'{len((HERE / "gb10.txt").read_text().splitlines())} shapes in {len(ORDERS)} orders, and with all blocks at once, as on a GB10')


def races(work):
    replay(work, flags=['-fsanitize=thread', '--param=tsan-distinguish-volatile=1', '-fno-builtin-memcpy', '-fno-builtin-memmove', '-fno-builtin-memset', '-DCUDA_EMU_SHARED_RACES'])


FAULTS = {  # a change of emu/cuda_emu.cpp, and shapes that must show it. It shows as well if the program stops
    'threads counted downwards in y': ('order', 'f->tid = {t % B.dims.x, t / B.dims.x % B.dims.y, t / B.dims.x / B.dims.y};', 'f->tid = {t % B.dims.x, B.dims.y - 1 - t / B.dims.x % B.dims.y, t / B.dims.x / B.dims.y};', {'8x4x1', '5x3x1', '3x5x7'}),
    'a number for a lane that is not there': ('zero', 'static const Lane none = {};', 'static const Lane none = {{1, 1, 1, 1}};', {'1x1x1', '7x1x1', '40x1x1', '5x3x1'}),
    'a __syncwarp that waits for 32 lanes': ('sync', '  mask &= lanes_of(warp);\n', '', {'1x1x1', '7x1x1', '40x1x1'}),
}


def faults(work):
    text = (ROOT / 'emu/cuda_emu.cpp').read_text()

    def shows(item):
        name, old, new, must = item
        assert text.count(old) == 1, old
        folder = work / name
        folder.mkdir()
        (folder / 'cuda_emu.cpp').write_text(text.replace(old, new))
        run(sys.argv[2], *FLAGS, '-O1', '-c', folder / 'cuda_emu.cpp', '-o', folder / 'changed.o')
        try:
            return must, wrong(build(folder, folder / 'changed.o'))
        except subprocess.CalledProcessError as error:
            assert error.returncode == -signal.SIGABRT, error
            return must, must
    with ThreadPoolExecutor(3) as pool:
        for what, (must, bad) in zip(FAULTS, pool.map(shows, FAULTS.values())):
            assert must <= bad, (what, bad)
            print(f'{what}: shows')


if __name__ == '__main__':
    if sys.argv[1] == 'digests':
        print('\n'.join(f'{value} {name}' for name, value in digests(Path(sys.argv[2]).read_bytes()).items()))
    else:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        with tempfile.TemporaryDirectory(prefix='block-shapes-') as folder:
            {'replay': replay, 'races': races, 'faults': faults}[sys.argv[1]](Path(folder))
