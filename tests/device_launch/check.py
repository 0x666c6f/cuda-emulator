"""Launches from inside a kernel against a GB10. README.md says what is compared.

check.py replay|races|stops|faults CXX OPT LIBRARY…
check.py digests FILE      the lines of gb10.txt from what launches wrote there"""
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
    """One line for each group: 64 bytes with its name and a length, then the bytes."""
    out, at = {}, 0
    while at < len(data):
        name, length = data[at:at + 64].rstrip(b'\0').decode().rsplit(' ', 1)
        at += 64 + int(length)
        out[name] = hashlib.sha256(data[at - int(length):at]).hexdigest()[:32]
    return out


def build(work, *first, flags=(), source='launches.cu'):
    cxx, opt, *libraries = sys.argv[2:]
    run(cxx, *FLAGS, *flags, f'-O{opt}', *(['-include', 'nvcc.h'] if source.endswith('.cu') else []), '-x', 'c++', '-c', HERE / source, '-o', work / 'one.o')
    run(cxx, '-pthread', work / 'one.o', *first, *(Path(x).resolve() for x in libraries), '-ldl', '-o', work / 'one')
    return work / 'one'


def wrong(program, blocks='ascending', warps='ascending', *more):
    out = program.with_name('out')
    run(program, out, *more, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': blocks, 'CUDA_EMU_WARP_ORDER': warps})
    got, want = digests(out.read_bytes()), dict(x.split(' ', 1)[::-1] for x in (HERE / 'gb10.txt').read_text().splitlines())
    assert got.keys() == want.keys()
    return {x for x in want if got[x] != want[x]}


def replay(work, *first, flags=()):
    program = build(work, *first, flags=flags)
    for order in ORDERS:
        bad = wrong(program, *order)
        assert not bad, (order, bad)
    bad = wrong(program, 'ascending', 'ascending', 'together')
    assert not bad, ('together', bad)
    print(f'{len((HERE / "gb10.txt").read_text().splitlines())} groups in {len(ORDERS)} orders, and with blocks side by side, as on a GB10')


def races(work):
    replay(work, flags=['-fsanitize=thread', '--param=tsan-distinguish-volatile=1', '-fno-builtin-memcpy', '-fno-builtin-memmove', '-fno-builtin-memset', '-DCUDA_EMU_SHARED_RACES'])


STOPS = {0: None, 1: 'emu::device_launch outside a kernel', 2: 'with another value than 0', 3: 'with another value than 0', 4: 'a stream that no kernel made', 5: "the test's shared region is too small", 6: 'a launch from inside a kernel',
         7: 'an instruction the emulator does not have'}


def stops(work):
    program = build(work, source='stops.cpp')
    for number, words in STOPS.items():
        done = subprocess.run([str(program), str(number)], capture_output=True, text=True, timeout=60)
        assert done.stdout == 'done\n' if words is None else done.returncode == -signal.SIGABRT and words in done.stderr, (number, done)
    print(f'{len(STOPS) - 1} cases stop, and one does not')


FAULTS = {  # a change of emu/cuda_emu.cpp, and groups that must show it
    'the last launch first': ('last', 'for (size_t i = made.all.size(); i-- > 0;)', 'for (size_t i = 0; i < made.all.size(); ++i)', {'tree', 'one stream', 'memory between', 'tails'}),
    'a tail launch in its turn': ('tail', 'stream == cudaStreamTailLaunch});\n  return cudaSuccess;', 'false});\n  return cudaSuccess;', {'tails'}),
    'more shared memory than CUDA gives a launch': ('bytes', 'bytes > 49152u', 'bytes > 101376u', {'sizes'}),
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
        return must, wrong(build(folder, folder / 'changed.o'))
    with ThreadPoolExecutor(3) as pool:
        for what, (must, bad) in zip(FAULTS, pool.map(shows, FAULTS.values())):
            assert must <= bad, (what, bad)
            print(f'{what}: shows in {sorted(bad)}')


if __name__ == '__main__':
    if sys.argv[1] == 'digests':
        print('\n'.join(f'{value} {name}' for name, value in digests(Path(sys.argv[2]).read_bytes()).items()))
    else:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        with tempfile.TemporaryDirectory(prefix='device-launch-') as folder:
            {'replay': replay, 'races': races, 'stops': stops, 'faults': faults}[sys.argv[1]](Path(folder))
