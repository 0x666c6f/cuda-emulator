# SPDX-License-Identifier: Apache-2.0
"""Kernels in CUDA graphs, against a GB10. README.md says what each line holds.

check.py replay|stops|faults CXX LIBRARY"""
import os
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WANT = (HERE / 'gb10.txt').read_text().splitlines()


def build(work, source, root=ROOT, library=None):
    env = {**os.environ, 'CXX': sys.argv[2], 'CUDA_EMULATOR_LIBRARY': str(Path(library or sys.argv[3]).resolve())}
    env.pop('CUDA_EMULATOR_CCCL', None)
    out = work / 'program'
    subprocess.run([sys.executable, '-IB', root / 'tools/emu_nvcc.py', '-std=c++17', '-O1', '-w', '-fmad=false', source, '-o', out], check=True, timeout=400, env=env)
    return out


def lines(program):
    return subprocess.run([program], check=True, stdout=subprocess.PIPE, text=True, timeout=300).stdout.splitlines()


def replay(work):
    got = lines(build(work, HERE / 'program.cu'))
    assert got == WANT, [x for x in zip(WANT, got) if x[0] != x[1]]
    print(f'{len(got)} lines of a GB10')


STOP = """#include <cuda_runtime.h>
template <class T> __global__ void copy(T* to, const T* from) { to[threadIdx.x] = from[threadIdx.x]; }
int main() {
  int* p;
  cudaMalloc(&p, 256);
  cudaStream_t s;
  cudaStreamCreate(&s);
  cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  copy<<<1, 32, 0, s>>>(p, p + 32);  // T comes from the arguments, and they are not exactly the parameters
}
"""


def stops(work):
    (work / 'stop.cu').write_text(STOP)
    done = subprocess.run([build(work, work / 'stop.cu')], stderr=subprocess.PIPE, text=True, timeout=60)
    assert done.returncode < 0 and 'a launch into a stream that records a graph: write the types of the kernel in the launch' in done.stderr, done
    print('a launch whose kernel has no address stops with its reason')


FAULTS = {  # changes of kernel_types.h, and lines that must differ
    'the arguments of the caller': ('  p->kernelParams = kept->at.data();\n', '  (void)kept->at.data();\n', None),
    'a launch that is not checked': ('if (!type || !fits(p.gridDim, p.blockDim) ||', 'if (!type ||', {'wrong while recording', 'no blocks'}),
}


def faults(work):
    for i, (what, (old, new, cases)) in enumerate(FAULTS.items()):
        here = work / str(i)
        shutil.copytree(ROOT / 'emu', here / 'emu')
        shutil.copytree(ROOT / 'tools', here / 'tools')
        text = (here / 'emu/kernel_types.h').read_text()
        assert text.count(old) == 1, (old, text.count(old))
        (here / 'emu/kernel_types.h').write_text(text.replace(old, new))
        done = subprocess.run([build(here, HERE / 'program.cu', here)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=300)
        got = done.stdout.splitlines()
        differ = {line.split(':')[0] for line in WANT if line not in got}
        assert differ and (cases is None or cases <= differ), (what, differ, done.returncode)
        print(f'{what}: {"the program ends early" if done.returncode else f"{len(differ)} of {len(WANT)} lines differ"}')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='graph-kernels-') as folder:
        {'replay': replay, 'stops': stops, 'faults': faults}[sys.argv[1]](Path(folder))
