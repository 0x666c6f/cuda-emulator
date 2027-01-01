# SPDX-License-Identifier: Apache-2.0
"""tools/emu_nvcc.py as the compiler of a project, against a GB10. README.md says what each part holds.

check.py project|options|refused|faults CXX LIBRARY
check.py cccl CXX LIBRARY CCCL"""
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
WANT = (HERE / 'project.gb10.txt').read_text().splitlines()


def tool(root=ROOT):
    return [sys.executable, '-IB', str(root / 'tools/emu_nvcc.py')]


def run(*cmd, **more):
    env = {**os.environ, 'CXX': sys.argv[2], 'CUDA_EMULATOR_LIBRARY': str(Path(sys.argv[3]).resolve()), **({'CUDA_EMULATOR_CCCL': sys.argv[4]} if len(sys.argv) > 4 else {})}
    return subprocess.run([str(c) for c in cmd], timeout=500, env=env, stdout=subprocess.PIPE, text=True, **more)


def make(source, out, *more, root=ROOT, **how):
    out.mkdir(exist_ok=True)
    return run('make', '-s', '-j3', '-C', source, f'NVCC={" ".join(tool(root))}', f'OUT={out}', *more, **how)


def project(work):
    source = work / 'project'
    shutil.copytree(HERE / 'project', source)
    out = work / 'out'
    assert make(source, out, stderr=subprocess.DEVNULL).returncode == 0
    for order in ('ascending', 'descending'):
        got = run('env', f'CUDA_EMU_BLOCK_ORDER={order}', out / 'program').stdout.splitlines()
        assert got == WANT, [x for x in zip(WANT, got) if x[0] != x[1]]
    assert make(source, out, '-q').returncode == 0, 'a second make has nothing to do'
    rules = (out / 'histogram.d').read_text().split('\n\n')[0]
    assert rules.startswith(f'{out}/histogram.o:') and f'{source}/inc/device.h' in rules and '/usr/include' not in rules, rules[:300]
    print(f'{len(WANT)} lines of a GB10 from a project of {len(list(source.rglob("*.*")))} files')


ONE = '#include <cstdio>\n#include <cuda_runtime.h>\n__global__ void k(int* p) { *p = VALUE; }\nint main() { int* p; cudaMallocManaged(&p, 4); k<<<1, 1>>>(p); printf("%d\\n", *p); }\n'


BOTH = """#include <cmath>
#include <sys/wait.h>
#include <cstdio>
#include <dlfcn.h>
#include <cuda_runtime.h>
__host__ __device__ float one(float x) { return expf(x) + std::sin(x); }
__device__ const void* none() { return NULL; }
__global__ void all(float* out) {
  unsigned t;
  asm("mov.u32 %0, %%tid.x;" : "=r"(t));  // behind a macro of the system
  out[t] = none() ? 0 : one(t * 0.013f);
}
int main() {
  float* v;
  cudaMallocManaged(&v, 4096);
  all<<<1, 1024>>>(v);
  const auto e = reinterpret_cast<float (*)(float)>(dlsym(RTLD_DEFAULT, "expf")), s = reinterpret_cast<float (*)(float)>(dlsym(RTLD_DEFAULT, "sinf"));
  int host = 0, device = 0;
  for (int i = 0; i < 1024; i++) {
    const float x = i * 0.013f, want = e(x) + s(x);
    host += one(x) != want, device += v[i] != want;
  }
  printf("%d %d\\n", host, device);
}
"""


def options(work):
    (work / 'one.cu').write_text(ONE)
    (work / 'same.txt').write_text(ONE)
    (work / 'more.rsp').write_text('-std=c++17 -DVALUE="4 + 5"')
    for i, (words, want) in enumerate({
            '-DVALUE=1 one.cu -o {}': 1, '--define-macro=VALUE=2 one.cu --output-file {}': 2, '-D VALUE=3 -x cu same.txt -o{}': 3, '-DUNUSED,VALUE=4 one.cu -o {}': 4, '@more.rsp one.cu -o {}': 9,
            '--options-file more.rsp one.cu -o {}': 9, '-fmad=false -ftz=false -prec-div=true -prec-sqrt=true -use-local-env -DVALUE=5 one.cu -o {}': 5,
            '-arch=sm_121a -gencode arch=compute_90,code=sm_90 -rdc=true -Xptxas -v,-O3 -Xlinker -rpath,/none -lcudart -DVALUE=6 one.cu -o {}': 6,
            '-extended-lambda --std c++20 -O3 -g -DVALUE=__cplusplus/100 one.cu -o {}': 2020}.items()):
        done = run(*tool(), *words.format(f'p{i}').split(' '), cwd=work, stderr=subprocess.PIPE)
        assert done.returncode == 0, (words, done.stderr[-500:])
        got = run(work / f'p{i}').stdout
        assert int(got) == want, (words, got)
        assert ('round twice' in done.stderr) == ('-fmad=false' not in words), done.stderr
    (work / 'to').mkdir()
    run(*tool(), '-w', '-DVALUE=7', '-c', 'one.cu', '-odir', 'to', cwd=work, check=True)
    run(*tool(), 'to/one.o', cwd=work, check=True)
    assert run(work / 'a.out').stdout == '7\n'
    assert 'one.cu' in run(*tool(), '-DVALUE=1', '-M', 'one.cu', cwd=work, check=True).stdout
    assert '*p = 1;' in run(*tool(), '-DVALUE=1', '-E', 'one.cu', cwd=work, check=True).stdout
    (work / 'both.cu').write_text(BOTH)
    run(*tool(), '-w', 'both.cu', '-o', 'both', cwd=work, check=True)
    host, device = map(int, run(work / 'both').stdout.split())
    assert host == 0 and device > 100, (host, device)
    bad = run(*tool(), '-w', '-DVALUE=nothing', '-c', 'one.cu', cwd=work, stderr=subprocess.PIPE)
    assert bad.returncode and 'one.cu:3:' in bad.stderr and not (work / 'one.o').exists(), bad.stderr  # an error has its place in the source
    nvtx(work)
    toolkit(work)
    print('14 command lines do what nvcc does with them, and the nvcc of a toolkit makes the modules')


NVRTC = '''#pragma once
#include <cstring>
inline int nvrtcGetPTXSize(int, size_t* n) { return *n = 4, 0; }
inline int nvrtcGetPTX(int, char* to) { return strcpy(to, "PTX"), 0; }
int nvrtcGetCUBINSize(int, size_t*);
int nvrtcGetCUBIN(int, char*);
'''
ASKS = '''#include <cstdio>
#include <nvrtc.h>
int main() { size_t n; char text[8]; nvrtcGetCUBINSize(0, &n), nvrtcGetCUBIN(0, text), printf("%zu %s\\n", n, text); }
'''


def nvtx(work):
    """Headers of NVTX in a folder of their own, behind those of the emulator"""
    place = work / 'marks'
    (place / 'nvtx3').mkdir(parents=True)
    (place / 'nvtx3/nvToolsExt.h').write_text('#pragma once\ninline int nvtxRangePushA(const char*) { return -2; }\n')
    (place / 'cuda_runtime.h').write_text('#error "not this one"\n')
    (work / 'marks.cu').write_text(ONE.replace('#include <cstdio>', '#include <cstdio>\n#include <nvtx3/nvToolsExt.h>').replace('VALUE', '9').replace('*p);', '*p + nvtxRangePushA("a"));'))
    run('env', f'CUDA_EMULATOR_NVTX={place}', *tool(), '-w', 'marks.cu', '-o', 'marked', cwd=work, check=True)
    assert run(work / 'marked').stdout == '7\n'


def toolkit(work):
    """A folder that stands for a toolkit: its nvcc writes down what it is asked for, and its nvrtc.h has the functions that a program with NVRTC calls"""
    place = work / 'toolkit'
    (place / 'bin').mkdir(parents=True)
    (place / 'include').mkdir()
    nvcc = place / 'bin/nvcc'
    nvcc.write_text('#!/bin/sh\nfor to; do :; done\necho "$@" > "$to"\n')
    nvcc.chmod(0o755)
    (place / 'include/nvrtc.h').write_text(NVRTC)
    (work / 'asks.cpp').write_text(ASKS)
    named = lambda *cmd, **more: run('env', f'CUDA_EMULATOR_NVCC={nvcc}', *tool(), *cmd, cwd=work, **more)
    named('-fatbin', '-arch=sm_90', '-use_fast_math', '-DA=1,B', '-ftz=true', '-I', 'inc', 'one.cu', '-o', 'one.fatbin', check=True)
    assert (work / 'one.fatbin').read_text().split() == '-ptx -arch=sm_121a -use_fast_math -DA=1 -DB -ftz=true -Iinc one.cu -o one.fatbin'.split()
    named('--cubin', 'one.cu', check=True)
    assert (work / 'one.cubin').exists()
    named('asks.cpp', '-o', 'asks', check=True)
    assert run(work / 'asks').stdout == '4 PTX\n'
    without = run(*tool(), 'asks.cpp', '-o', 'none', cwd=work, stderr=subprocess.PIPE)
    assert without.returncode and 'CUDA_EMULATOR_NVCC' in without.stderr, without.stderr


REFUSED = {'-use_fast_math': 'not there', '-ftz=true': 'changes the numbers', '--prec-div=false': 'changes the numbers', '-prec-sqrt false': 'changes the numbers', '-ptx': 'needs the nvcc of a toolkit', '--cubin': 'needs the nvcc of a toolkit',
           '--unknown-thing': 'not known here', '-dryrun': '-v shows', '-lib': 'use ar', '-x fortran': 'not known here', 'one.f90': 'not known here', '-c one.cu one.cu': 'more than one source'}


def refused(work):
    (work / 'one.cu').write_text(ONE)
    for words, says in REFUSED.items():
        done = run(*tool(), *words.split(' '), 'one.cu', '-o', 'out', cwd=work, stderr=subprocess.PIPE)
        assert done.returncode == 1 and done.stderr.startswith('emu_nvcc: ') and says in done.stderr and not (work / 'out').exists(), (words, done)
    print(f'{len(REFUSED)} command lines are refused')


def cccl(work):
    want = (HERE / 'cccl.gb10.txt').read_text()
    run(*tool(), '-O2', '-fmad=false', HERE / 'cccl/sorted.cu', '-o', work / 'program', check=True)
    got = run(work / 'program').stdout
    assert got == want, (got, want)
    print(f'{len(want.splitlines())} lines of a GB10 with Thrust, CUB, a launch and FP64 functions in one source')


FAULTS = {  # changes of the emulator, and the lines that differ
    'FP64 functions of the host': (('tools/emu_nvcc.py', '''#include "host_math.h"''', '#include "device_math.h"'), {'double'}),
    'a limit that a launch does not hear of': (('emu/launch_syntax.h', 'how.bytes <= size_t(occupancy::most_shared(kernel))', 'how.bytes <= 101376'), {'at first, 49156 bytes', 'limit 0, 500 bytes', 'limit 60000, 60004 bytes'}),
}


def faults(work):
    def one(item):
        i, (what, ((file, old, new), cases)) = item
        root = work / str(i)
        shutil.copytree(ROOT / 'emu', root / 'emu')
        shutil.copytree(ROOT / 'tools', root / 'tools')
        text = (root / file).read_text()
        assert text.count(old) == 1, (file, old, text.count(old))
        (root / file).write_text(text.replace(old, new))
        assert make(HERE / 'project', work / f'out{i}', root=root, stderr=subprocess.DEVNULL).returncode == 0
        got = run(work / f'out{i}' / 'program').stdout.splitlines()
        differ = {line.split(':')[0] for line in WANT if line not in got}
        assert cases <= differ and len(differ) < len(WANT) - 10, (what, differ)
        return f'{what}: {len(differ)} of {len(WANT)} lines differ'
    with ThreadPoolExecutor(2) as pool:
        print(*pool.map(one, enumerate(FAULTS.items())), sep='\n')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='nvcc-command-') as folder:
        {'project': project, 'options': options, 'refused': refused, 'cccl': cccl, 'faults': faults}[sys.argv[1]](Path(folder).resolve())
