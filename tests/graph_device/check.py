# SPDX-License-Identifier: Apache-2.0
"""Graphs that kernels launch, and nodes that they change, against a GB10. README.md says what each part holds.

check.py replay|driver|faults CXX LIBRARY"""
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WANT = {name: (HERE / f'{name}.gb10.txt').read_text().splitlines() for name in ('launch', 'update', 'driver')}
REASON = 'cudaGraphLaunch in a kernel that no graph runs'
ENV = {**{k: v for k, v in os.environ.items() if not k.startswith('CUDA_EMULATOR_')}, 'CXX': sys.argv[2], 'CUDA_EMULATOR_LIBRARY': str(Path(sys.argv[3]).resolve())}


def build(out, source, *more):
    subprocess.run([sys.executable, '-IB', ROOT / 'tools/emu_nvcc.py', '-std=c++17', '-O1', '-w', HERE / source, *more, '-o', out], check=True, timeout=400, env=ENV)
    return out


def run(*command, **more):
    return subprocess.run([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300, env={**ENV, **more})


def differ(want, got):
    return [x for x in zip(want, got) if x[0] != x[1]] or (len(want), len(got))


def replay(work):
    for name in ('launch', 'update'):
        program = build(work / name, f'{name}.cu')
        for order in ('ascending', 'descending'):
            done = run(program, CUDA_EMU_BLOCK_ORDER=order)
            got = done.stdout.splitlines()
            assert done.returncode == 0 and got == WANT[name], (done.returncode, done.stderr[-500:], differ(WANT[name], got))
        print(f'{name}: {len(got)} lines of a GB10')
    done = run(work / 'launch', 'alone')  # 801 at the launch on a GB10
    assert done.returncode == -6 and REASON in done.stderr and not done.stdout, done
    print('a launch by a kernel that no graph runs stops with its reason')


def driver(work):
    done = run(build(work / 'driver', 'driver.cpp', '-lcuda'), HERE / 'module.ptx')
    got = done.stdout.splitlines()
    assert done.returncode == 0 and got == WANT['driver'], (done.returncode, done.stderr[-500:], differ(WANT['driver'], got))
    print(f'{len(got)} lines of a GB10 through the driver')


FAULTS = {  # changes of runtime_core.cpp, and the words of the only lines that differ then
    'the last tail first': ('behind.rbegin(), behind.rend()', 'behind.begin(), behind.end()', ('two tails', 'tails of a tail', 'tails: ')),
    '121 graphs beside one': ('of->launched_beside >= 120', 'of->launched_beside >= 121', ('121 forget', '125 forget', 'siblings: ')),
    'no upload': (' || !it->second.uploaded) return', ') return', ('not uploaded', 'behind it')),
    'half of an array of changes': ('for (const bool look : {true, false}) {\n    for (size_t i = 0; i < count; ++i) {\n      const cudaGraphKernelNodeUpdate&', 'for (const bool look : {false}) {\n    for (size_t i = 0; i < count; ++i) {\n      const cudaGraphKernelNodeUpdate&', ('the second is wrong', '  again')),
}


def faults(work):
    text = (ROOT / 'emu/runtime_core.cpp').read_text()
    for i, (what, (old, new, words)) in enumerate(FAULTS.items()):
        here = work / str(i)
        here.mkdir()
        assert text.count(old) == 1, (old, text.count(old))
        (here / 'runtime_core.cpp').write_text(text.replace(old, new))
        subprocess.run([sys.argv[2], '-std=c++17', '-O1', '-w', '-pthread', '-ffp-contract=off', '-fno-strict-aliasing', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}', '-c', here / 'runtime_core.cpp',
                        '-o', here / 'runtime_core.o'], check=True, timeout=400)
        name = 'update' if 'array' in what else 'launch'
        got = run(build(here / 'program', f'{name}.cu', here / 'runtime_core.o')).stdout.splitlines()
        assert len(got) == len(WANT[name]), (what, len(got))
        lines = [w for w, g in zip(WANT[name], got) if w != g]
        assert lines and all(line.startswith(words) for line in lines), (what, lines)
        print(f'{what}: {len(lines)} of {len(got)} lines differ')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='graph-device-') as folder:
        {'replay': replay, 'driver': driver, 'faults': faults}[sys.argv[1]](Path(folder))
