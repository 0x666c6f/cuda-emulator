# SPDX-License-Identifier: Apache-2.0
"""The functions of the runtime that a kernel can call, against a GB10. README.md says what each part holds.

check.py replay|driver|stops|faults CXX LIBRARY"""
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WANT = (HERE / 'gb10.txt').read_text().splitlines()
ENV = {**{k: v for k, v in os.environ.items() if not k.startswith('CUDA_EMULATOR_')}, 'CXX': sys.argv[2], 'CUDA_EMULATOR_LIBRARY': str(Path(sys.argv[3]).resolve())}
# In C++ nobody knows how much shared memory a kernel has itself. These parts ask for a kernel that has some
OWN = {'functions 5', 'functions 6', 'functions 7', 'functions 8'}
STOPS = ['another value than 0', 'another value than 0', 'a stream that no kernel made', 'or that is destroyed', 'destroys a stream that no kernel made', 'uses an event that no kernel made', 'does not have it',
         'without a place for the answer', 'without a kernel', 'with an array']


def build(out, source, *more):
    subprocess.run([sys.executable, '-IB', ROOT / 'tools/emu_nvcc.py', '-std=c++17', '-O1', '-w', HERE / source, *more, '-o', out], check=True, timeout=400, env=ENV)
    return out


def run(*command, **more):
    return subprocess.run([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300, env={**ENV, **more})


def differ(got, want=WANT):
    """The launches whose lines are not those of the GB10"""
    assert len(got) == len(want), (len(got), len(want))
    names, name = [], ''
    for w, g in zip(want, got):
        name = name if w.startswith('  ') else w.split(':')[0]
        if w != g and name not in names:
            names.append(name)
    return names


def replay(work):
    program = build(work / 'program', 'program.cu')
    for order in ('ascending', 'descending'):
        done = run(program, CUDA_EMU_BLOCK_ORDER=order)
        assert done.returncode == 0 and set(differ(done.stdout.splitlines())) == OWN, (done.returncode, done.stderr[-500:], differ(done.stdout.splitlines()))
    print(f'{len(WANT)} lines of a GB10, but for {len(OWN)} answers about a kernel with shared memory of its own')


def driver(work):
    done = run(build(work / 'driver', 'driver.cpp', '-lcuda'), HERE / 'module.ptx')
    assert done.returncode == 0 and done.stdout.splitlines() == WANT, (done.returncode, done.stderr[-500:], differ(done.stdout.splitlines()))
    print(f'{len(WANT)} lines of a GB10 through PTX')


def stops(work):
    program = build(work / 'stops', 'stops.cu')
    for i, reason in enumerate(STOPS):
        done = run(program, i)
        assert done.returncode == -6 and reason in done.stderr, (i, done)
    print(f'{len(STOPS)} calls stop with their reasons')


FAULTS = {  # changes of device_runtime.cpp, and the launches that differ then
    'the first error, not the last': ('  if (error) thread_error()', '  if (error && !thread_error().error) thread_error()', {'device 6'}),
    'the direction of nothing': ('  if (!width || !height) return cudaSuccess;\n', '', {'work 2', 'work 27'}),
    'an error stays for the next launch': ('mine.grid != grid || ', '', {'device 9'}),
    'the pitch of a single row': ('(size.height == 1 && size.depth == 1)', 'false', {'work 28'}),
    'the rows of a slice': (' && (of_slice >= size.height || size.depth == 1)', '', {'work 27', 'work 28'}),
    'an event with timing': ('(flags != cudaEventDisableTiming && flags != (cudaEventDisableTiming | cudaEventBlockingSync))', 'flags > 3', {'work 19'}),
}


def faults(work):
    text = (ROOT / 'emu/device_runtime.cpp').read_text()
    for i, (what, (old, new, launches)) in enumerate(FAULTS.items()):
        here = work / str(i)
        here.mkdir()
        assert text.count(old) == 1, (old, text.count(old))
        (here / 'device_runtime.cpp').write_text(text.replace(old, new))
        subprocess.run([sys.argv[2], '-std=c++17', '-O1', '-w', '-pthread', '-ffp-contract=off', '-fno-strict-aliasing', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}', '-c', here / 'device_runtime.cpp',
                        '-o', here / 'device_runtime.o'], check=True, timeout=400)
        got = set(differ(run(build(here / 'program', 'program.cu', here / 'device_runtime.o')).stdout.splitlines())) - OWN
        assert got == launches, (what, got)
        print(f'{what}: {len(got)} launches differ')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='device-runtime-') as folder:
        {'replay': replay, 'driver': driver, 'stops': stops, 'faults': faults}[sys.argv[1]](Path(folder))
