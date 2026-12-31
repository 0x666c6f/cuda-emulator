# SPDX-License-Identifier: Apache-2.0
"""Copies, barriers and rows in `__shared__` variables. README.md says what each part holds.

check.py replay|faults|stops CXX OPT LIBRARY… (stops: the library, then the one with the race check)
check.py digests FOLDER                       the lines of gb10.txt from the files that replay wrote there"""
import hashlib
import os
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}']
RACES = ['-DCUDA_EMU_SHARED_RACES', '-fno-lto', '-fsanitize=thread', '--param=tsan-distinguish-volatile=1', '-fno-builtin-memcpy', '-fno-builtin-memmove', '-fno-builtin-memset']
PARTS = 'copies', 'bulk', 'rows', 'fragments', 'cluster'


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=200, **more)


def built(work, name, source='replay.cu', flags=(), libraries=None, change=None):
    cxx, opt, *more = sys.argv[2:]
    raw, low = work / f'{name}.raw.ii', work / f'{name}.ii'
    run(cxx, *FLAGS, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / source, '-o', raw, check=True)
    if change:
        text = raw.read_text()
        assert text.count(change[0]) >= 1, change
        raw.write_text(text.replace(change[0], change[1], 1))
    run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', raw, '-o', low, '--strict', check=True, stdout=subprocess.DEVNULL)
    run(cxx, *FLAGS, *flags, f'-O{opt}', '-c', low, '-o', work / f'{name}.o', check=True)
    run(cxx, '-pthread', work / f'{name}.o', *(Path(x).resolve() for x in libraries or more[:1]), '-o', work / name, check=True)
    return work / name


def digest(program, part, work, order='ascending'):
    out = work / f'{program.name}.{part}'
    done = run(program, part, out, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order}, stderr=subprocess.PIPE, text=True)
    assert done.returncode in (0, -6), done
    return hashlib.sha256(out.read_bytes()).hexdigest() if done.returncode == 0 else done.stderr.strip().split(' (block')[0]


def recorded():
    return dict(line.split() for line in (HERE / 'gb10.txt').read_text().splitlines() if line[0] != '#')


def replay(work):
    program, want = built(work, 'replay'), recorded()
    for order in ('ascending', 'descending', 'seeded:3'):
        for part in PARTS:
            assert digest(program, part, work, order) == want[part], (part, order)
    print('five kernels with the bytes of a GB10, in three orders of the blocks')


FAULTS = {
    'a copy that is not waited for': ('copies', ('cp.async.wait_group 0;', 'cp.async.wait_group 1;')),
    'eight bytes from another place': ('copies', ('[%1+16], 8;', '[%1+24], 8;')),
    'a bulk copy to another place': ('bulk', ('[%0], [%1], %2, [%3];', '[%0+16], [%1], %2, [%3];')),
    'zeros in another place': ('rows', ('st.bulk.shared::cta [%0]', 'st.bulk.shared::cta [%0+8]')),
    'rows that are not transposed': ('rows', ('x4.trans.shared', 'x4.shared')),
    'columns for rows of a factor': ('fragments', ('wmma.load.b.sync.aligned.col', 'wmma.load.b.sync.aligned.row')),
    'a piece for the first block only': ('cluster', ('"h"((uint16_t)3)', '"h"((uint16_t)1)')),
}


def faults(work):
    want = recorded()

    def one(i, part, change):
        return digest(built(work, f'fault{i}', change=change), part, work)
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda x: one(x[0], *x[1]), enumerate(FAULTS.values())))
    for (what, (part, _)), got in zip(FAULTS.items(), results):
        assert got != want[part], what
        print(f'{what}: {got if "cuda_emu" in got else "other bytes"}')


STOPS = {  # number of stops.cu: what it says. Nothing: it runs
    0: '', 1: 'cp.async/ldmatrix: address outside', 2: 'an address outside the block', 3: 'mbarrier.init.shared::cta.b64: invalid', 4: 'not aligned', 5: 'something else has written over an mbarrier',
}


def stops(work):
    library, races = sys.argv[4:]
    plain = built(work, 'stops', 'stops.cu')
    for number, words in STOPS.items():
        done = run(plain, number, capture_output=True, text=True)
        assert done.returncode == (-6 if words else 0) and words in done.stderr, (number, done)
    checked = built(work, 'races', 'stops.cu', RACES, [races, library])
    done = run(checked, 0, capture_output=True, text=True)
    assert done.returncode == -6 and 'the race check does not know copies' in done.stderr, done
    print(f'{len(STOPS) - 1} mistakes stop, and so does the race check')


if __name__ == '__main__':
    if sys.argv[1] == 'digests':
        for part in PARTS:
            print(part, hashlib.sha256((Path(sys.argv[2]) / part).read_bytes()).hexdigest())
    else:
        # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
        resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
        with tempfile.TemporaryDirectory(prefix='shared-variables-') as folder:
            {'replay': replay, 'faults': faults, 'stops': stops}[sys.argv[1]](Path(folder))
