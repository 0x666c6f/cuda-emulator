# SPDX-License-Identifier: Apache-2.0
"""Copies to and from CUDA arrays and surface objects, against a GB10. README.md says what each line holds.

check.py replay|stops|faults CXX LIBRARY"""
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-O1', '-w', '-pthread', '-ffp-contract=off', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-DCUDA_EMU_ENABLE_TEXTURES', '-DCUDA_EMU_ENABLE_VECTORS',
         f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}']


def build(work, name, *first):
    out = work / name
    subprocess.run([sys.argv[2], *FLAGS, '-include', 'nvcc.h', '-include', 'last_error.h', '-x', 'c++', HERE / f'{name}.cu', '-x', 'none', *first, sys.argv[3], '-o', out], check=True, timeout=300)
    return out


def lines(program):
    out = subprocess.run([program], check=True, stdout=subprocess.PIPE, text=True, timeout=300).stdout
    return out.splitlines()


def want(name):
    return (HERE / f'{name}.gb10.txt').read_text().splitlines()


def replay(work):
    for name in ('copies', 'surfaces'):
        got = lines(build(work, name))
        assert got == want(name), [x for x in zip(want(name), got) if x[0] != x[1]]
        print(f'{len(got)} lines of a GB10: {name}')


def stops(work):
    program = build(work, 'stops')
    for i, words in enumerate(('invalid or expired surface object', 'a copy with a CUDA array in a stream that records a graph')):
        done = subprocess.run([program, str(i)], stderr=subprocess.PIPE, text=True, timeout=60)
        assert done.returncode < 0 and words in done.stderr, (i, done)
    print('2 uses stop with their reason')


FAULTS = {  # changes of array_functions.cpp, the program that notices, and its lines that must differ
    'whole texels': (('unsigned char* const at = a.data + y * a.pitch + x;\n  way == To ? rows', 'unsigned char* const at = a.data + y * a.pitch + x / a.texel * a.texel;\n  way == To ? rows'), 'copies', {'cudaMemcpy2DToArray', 'cudaMemcpy2DFromArray'}),
    'nothing done before an error': (('if (x > pitch) return cudaErrorInvalidValue;', 'if (x > pitch || copy(y + (x + bytes - 1) / pitch, 0, 0, 0, 1)) return cudaErrorInvalidValue;'), 'copies', {'cudaMemcpyToArray', 'cudaMemcpyFromArrayAsync'}),
    'a direction that nobody checks': (('if (!known(kind, way)) return cudaErrorInvalidMemcpyDirection;\n  if (!m.at', 'if (!m.at'), 'copies', {'cudaMemcpy2DToArray'}),
    'layers as a volume': (('return a.extent.height ? cudaSurfaceType2DLayered : cudaSurfaceType1DLayered;', 'return a.extent.height ? cudaSurfaceType3D : cudaSurfaceType1DLayered;'), 'surfaces', None),
}


def faults(work):
    source = (ROOT / 'emu/array_functions.cpp').read_text()

    def one(item):
        i, (what, ((old, new), name, cases)) = item
        assert source.count(old) == 1, (old, source.count(old))
        here = work / str(i)
        here.mkdir()
        (here / 'array_functions.cpp').write_text(source.replace(old, new))
        subprocess.run([sys.argv[2], *FLAGS, '-c', here / 'array_functions.cpp', '-o', here / 'array_functions.o'], check=True, timeout=300)
        program = build(here, name, here / 'array_functions.o')  # in front of the library, which has its own
        if cases is None:
            done = subprocess.run([program], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=300)
            assert done.returncode < 0 and 'surface geometry mismatch' in done.stderr, (what, done)
            return f'{what}: stops'
        got = lines(program)
        differ = {line.split(':')[0] for line in want(name) if line not in got}
        assert cases <= differ and len(differ) < len(want(name)), (what, differ)
        return f'{what}: {len(differ)} of {len(want(name))} lines differ'
    with ThreadPoolExecutor(3) as pool:
        print(*pool.map(one, enumerate(FAULTS.items())), sep='\n')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='array-copies-') as folder:
        {'replay': replay, 'stops': stops, 'faults': faults}[sys.argv[1]](Path(folder))
