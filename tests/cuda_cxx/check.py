# SPDX-License-Identifier: Apache-2.0
"""CUDA's C++ runtime on the emulator against a GB10. README.md says what each part holds.

check.py replay|faults|stops CXX OPT LIBRARY CCCL"""
import importlib.util
import os
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cccl_check', HERE.parent / 'cccl/check.py')
cccl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cccl)
WANT = (HERE / 'program.gb10.txt').read_text().splitlines()


def lines(program, order='ascending'):
    done = subprocess.run([program], capture_output=True, text=True, timeout=300, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order})
    return done, done.stdout.splitlines()


def replay(work):
    def one(name):
        want = (HERE / f'{name}.gb10.txt').read_text().splitlines()
        program = cccl.build(work / name, 0, source=HERE / f'{name}.cu')
        for order in ('ascending', 'descending'):
            done, got = lines(program, order)
            assert done.returncode == 0 and got == want, (name, order, done.returncode, done.stderr[-500:], [x for x in zip(want, got) if x[0] != x[1]])
        return f'{name}: {len(want)} lines of a GB10, with the blocks in two orders'
    with ThreadPoolExecutor(2) as pool:
        print(*pool.map(one, ('program', 'sync')), sep='\n')


LAUNCH = 'emu/include/cuda/__launch/launch.h'
FAULTS = {  # changes of the emulator and the cases that must differ
    'one functor for all threads': ((LAUNCH, 'Kernel mine = kernel;', 'Kernel& mine = const_cast<Kernel&>(kernel);'), {'a functor of its own', "the caller's"}),
    'blocks that do not know their cluster': ((LAUNCH, 'run_grid(grid_of_blocks, threads, group, config', 'run_grid(grid_of_blocks, threads, config'), {'clusters'}),
    'blocks that are not there at once': ((LAUNCH, 'if (blocks > 1) ::emu::blocks_together(uint32_t(blocks)', 'if (false) ::emu::blocks_together(uint32_t(blocks)'), {'a cooperative launch'}),
    'any size of shared memory': (('emu/include/cuda/__driver/driver_api.h', 'value < 0 || value > 101376', 'value < 0'), {'more than a device has:'}),
    'a block that is taken and lost': (('emu/include/cuda/__functional/for_each_canceled.h', 'if (!canceled) return;', 'if (!canceled || first.x == 7) return;'), {'taken work', 'taken work of a plane'}),
    'an index that nobody asked for': (('emu/include/cuda/__functional/for_each_canceled.h', 'index = ::dim3(first.x, Rank >= 2 ? first.y : 1,', 'index = ::dim3(first.x, Rank >= 2 ? first.y : 0,'), {'taken work'}),
}


def faults(work):
    def one(item):
        i, (what, (change, cases)) = item
        done, got = lines(cccl.build(work / str(i), 0, (change,), HERE / 'program.cu'))
        differ = {line for line in WANT if line not in got}
        missing = {c for c in cases if not any(line.startswith(c + ' ') for line in differ)}
        assert differ and len(differ) < len(WANT) and not missing, (what, missing, done.stderr[-300:])
        return f'{what}: {len(differ)} of {len(WANT)} lines differ'
    with ThreadPoolExecutor(3) as pool:
        print(*pool.map(one, enumerate(FAULTS.items())), sep='\n')


STOPS = {
    'clusters': 'a cooperative launch with clusters',
    'blocks': 'a cooperative launch of more than 256 blocks',
}


def stops(work):
    program = cccl.build(work / 'stops', 0, source=HERE / 'stops.cu')
    for case, words in STOPS.items():
        done = subprocess.run([program, case], capture_output=True, text=True, timeout=100)
        assert done.returncode == -6 and words in done.stderr, (case, done)
    done = subprocess.run([program, 'ok'], capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done
    print(f'{len(STOPS)} launches that the emulator does not have stop')


if __name__ == '__main__':
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='cuda-cxx-') as folder:
        {'replay': replay, 'faults': faults, 'stops': stops}[sys.argv[1]](Path(folder))
