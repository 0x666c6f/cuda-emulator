# SPDX-License-Identifier: Apache-2.0
"""Launches and graph nodes with attributes, against a GB10. README.md says what each part holds.

check.py replay|driver|stops|faults CXX LIBRARY"""
import os
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WANT = {name: (HERE / f'{name}.gb10.txt').read_text().splitlines() for name in ('launches', 'nodes', 'driver')}
ENV = {**{k: v for k, v in os.environ.items() if not k.startswith('CUDA_EMULATOR_')}, 'CXX': sys.argv[2], 'CUDA_EMULATOR_LIBRARY': str(Path(sys.argv[3]).resolve())}


def build(out, source, *more):
    subprocess.run([sys.executable, '-IB', ROOT / 'tools/emu_nvcc.py', '-std=c++17', '-O1', '-w', HERE / source, *more, '-o', out], check=True, timeout=400, env=ENV)
    return out


def run(*command):
    return subprocess.run([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300, env=ENV)


def same(name, done):
    got = done.stdout.splitlines()
    assert done.returncode == 0 and got == WANT[name], (done.returncode, done.stderr[-500:], [x for x in zip(WANT[name], got) if x[0] != x[1]][:5], len(got))
    print(f'{name}: {len(got)} lines of a GB10')


def replay(work):
    for name in ('launches', 'nodes'):
        same(name, run(build(work / name, f'{name}.cu')))
    done = run(work / 'nodes', 'other')
    assert done.returncode == -6 and 'cudaGraphExecUpdate with other clusters' in done.stderr, done
    print('new clusters for an executable graph stop with their reason')


def driver(work):
    same('driver', run(build(work / 'driver', 'driver.cpp', '-lcuda'), HERE / 'module.ptx'))


def stops(work):
    program = build(work / 'stops', 'stops.cu')
    for i, reason in enumerate(('a cooperative launch of more than 256 blocks', 'a cooperative launch with clusters', 'a preferred cluster of more than 12 blocks', 'a barrier of this_grid() in a launch that is not cooperative')):
        done = run(program, i)
        assert done.returncode == -6 and reason in done.stderr, done
        print(reason)


ATTRIBUTES, RUNTIME = 'emu/launch_attributes.cpp', 'emu/runtime_core.cpp'
FAULTS = {  # a change of the library, the program that sees it, and how the lines begin that differ
    'much shared memory is a wrong value': (ATTRIBUTES, 'return cudaErrorCooperativeLaunchTooLarge;  // too', 'return cudaErrorInvalidValue;  // too', 'launches', ('cooperative with 49153',)),
    'a preferred dimension alone': (ATTRIBUTES, 'if (!with.clusters || p.x % c.x', 'if (!with.clusters) return cudaSuccess;\n  if (p.x % c.x', 'launches', ('11 of',)),
    'all numbers of a domain': (ATTRIBUTES, 'unsigned(v->memSyncDomain) <= cudaLaunchMemSyncDomainRemote', 'true', 'launches', ('10 with',)),
    'a kernel forgets the clusters that it declares': (ATTRIBUTES, 'kernel_types->declared(p.func, &own))', 'false)', 'launches', ('declared',)),
    'edges of the port 3': (RUNTIME, 'return e.from_port == 2 ||', 'return e.from_port >= 2 ||', 'nodes', ('edge 0-', )),
    'an event without its port': (RUNTIME, 'early ? CUgraphEdgeData{1, 0, 1, {}}', 'early ? CUgraphEdgeData{}', 'nodes', ('an event: 3 nodes',)),
    'a refused launch leaves the recording': (RUNTIME, '    invalidate_capture_id_locked(s, sr->capture_id);\n    return e;\n  }\n  GraphNodeRecord* nr = nullptr;\n  if (const cudaError_t e = capture_kernel_node_locked', '    return e;\n  }\n  GraphNodeRecord* nr = nullptr;\n  if (const cudaError_t e = capture_kernel_node_locked', 'nodes', ('recorded with 11', 'too many blocks', 'clusters that')),
}


def fault(work, i, what):
    file, old, new, name, words = FAULTS[what]
    here = work / str(i)
    here.mkdir()
    text = (ROOT / file).read_text()
    assert text.count(old) == 1, (what, text.count(old))
    source = here / Path(file).name
    source.write_text(text.replace(old, new))
    subprocess.run([sys.argv[2], '-std=c++17', '-O0', '-w', '-pthread', '-ffp-contract=off', '-fno-strict-aliasing', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}', '-c', source, '-o', here / 'changed.o'], check=True, timeout=400)
    got = run(build(here / 'program', f'{name}.cu', here / 'changed.o')).stdout.splitlines()
    lines = sorted(set(WANT[name]) ^ set(got))
    assert lines and all(line.startswith(words) for line in lines), (what, lines[:5])
    return f'{what}: {len(lines)} lines more or less'


def faults(work):
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(lambda x: fault(work, *x), enumerate(FAULTS)):
            print(line)


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='launch-attributes-') as folder:
        {'replay': replay, 'driver': driver, 'stops': stops, 'faults': faults}[sys.argv[1]](Path(folder))
