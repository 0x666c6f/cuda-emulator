# SPDX-License-Identifier: Apache-2.0
"""Conditional nodes of CUDA graphs against a GB10. README.md says what each part holds.

check.py replay|driver|faults CXX LIBRARY"""
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WANT = (HERE / 'gb10.txt').read_text().splitlines()
ALONE = {'too early': 1, 'too late': 1, 'foreign': 0, 'foreign, both ready': 0, 'between': 1, 'another graph': 1}  # 1: a fault on a GB10
REASON = 'cudaGraphSetConditional: the graph that runs has no conditional node with this handle, or no graph runs'


def build(work, source, *more, root=ROOT):
    env = {**os.environ, 'CXX': sys.argv[2], 'CUDA_EMULATOR_LIBRARY': str(Path(sys.argv[3]).resolve())}
    for name in ('CUDA_EMULATOR_CCCL', 'CUDA_EMULATOR_NVCC', 'CUDA_EMULATOR_DEVICE_CODE', 'CUDA_EMULATOR_PTX'):
        env.pop(name, None)
    out = work / 'program'
    subprocess.run([sys.executable, '-IB', root / 'tools/emu_nvcc.py', '-std=c++17', '-O1', '-w', source, *more, '-o', out], check=True, timeout=400, env=env)
    return out


def run(*command):
    return subprocess.run([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)


def replay(work):
    program = build(work, HERE / 'program.cu')
    for order in ('ascending', 'descending'):
        done = run('env', f'CUDA_EMU_BLOCK_ORDER={order}', program)
        got = done.stdout.splitlines()
        assert done.returncode == 0 and got == WANT, (done.returncode, done.stderr[-500:], [x for x in zip(WANT, got) if x[0] != x[1]], len(got))
    print(f'{len(WANT)} lines of a GB10')
    gb10 = (HERE / 'alone.gb10.txt').read_text()
    for what, fault in ALONE.items():
        done = run(program, what)
        if fault:
            assert done.returncode < 0 and REASON in done.stderr and f'\n{what}: 0 ' in '\n' + gb10 and '700' in next(x for x in gb10.splitlines() if x.startswith(what)), done
        else:
            assert done.returncode == 0 and '\n' + done.stdout in '\n' + gb10, done
    print(f'{sum(ALONE.values())} faults of a GB10 stop with their reason')


def driver(work):
    want = (HERE / 'driver.gb10.txt').read_text().splitlines()
    program = build(work, HERE / 'driver.cpp', '-lcuda')
    env = {**os.environ, 'CXX': sys.argv[2], 'CUDA_EMULATOR_LIBRARY': str(Path(sys.argv[3]).resolve())}
    env.pop('CUDA_EMULATOR_PTX', None)
    done = subprocess.run([program, HERE / 'module.ptx'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=400, env=env)
    got = done.stdout.splitlines()
    assert done.returncode == 0 and got == want, (done.returncode, done.stderr[-500:], [x for x in zip(want, got) if x[0] != x[1]])
    print(f'{len(want)} lines of a GB10 through the driver')


FAULTS = {  # changes of runtime_core.cpp, and words of the lines that must differ. All others stay
    'a body for each value of an if': ('type == CU_GRAPH_COND_TYPE_IF ? !now() : now()', 'now()', ('if', 'given', 'start', 'node in a body', 'ran', 'update')),
    'the start value each time that nobody asks for it': ('if (c.each_launch) at->second = c.start;', 'at->second = c.start;', ('flags 0',)),
    'a second executable graph': ('twice |= x.second.source == graph;', 'twice |= false;', ('once more', 'after the end')),
    'a node of the host in a body': ("r.type != CU_GRAPH_NODE_TYPE_CONDITIONAL) {\n      return n;", "r.type != CU_GRAPH_NODE_TYPE_CONDITIONAL && r.type != CU_GRAPH_NODE_TYPE_HOST) {\n      return n;", ('host', 'refused')),
}


def faults(work):
    for i, (what, (old, new, words)) in enumerate(FAULTS.items()):
        here = work / str(i)
        here.mkdir()
        text = (ROOT / 'emu/runtime_core.cpp').read_text()
        assert text.count(old) == 1, (old, text.count(old))
        (here / 'runtime_core.cpp').write_text(text.replace(old, new))
        subprocess.run([sys.argv[2], '-std=c++17', '-O1', '-w', '-pthread', '-ffp-contract=off', '-fno-strict-aliasing', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}', '-c', here / 'runtime_core.cpp',
                        '-o', here / 'runtime_core.o'], check=True, timeout=400)
        got = run(build(here, HERE / 'program.cu', here / 'runtime_core.o')).stdout.splitlines()
        differ = [line for line in WANT if line not in got]
        assert differ and all(any(w in line for w in words) for line in differ), (what, differ)
        print(f'{what}: {len(differ)} of {len(WANT)} lines differ')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='graph-conditional-') as folder:
        {'replay': replay, 'driver': driver, 'faults': faults}[sys.argv[1]](Path(folder))
