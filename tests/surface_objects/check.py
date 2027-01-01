# SPDX-License-Identifier: Apache-2.0
"""The runtime's surface objects over CUDA arrays against a GB10, and the one table that the driver shares with them.
README.md says what each part holds.

check.py replay|identity|stops|faults CXX LIBRARY"""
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
SOURCE = ROOT / 'emu/surface_objects.cpp'


def build(work, name, *first):
    out = work / name
    source = HERE / (f'{name}.cpp' if name == 'identity' else f'{name}.cu')
    subprocess.run([sys.argv[2], *FLAGS, '-include', 'nvcc.h', '-include', 'last_error.h', '-x', 'c++', source, '-x', 'none', *first, sys.argv[3], '-o', out], check=True, timeout=300)
    return out


def lines(program):
    return subprocess.run([program], check=True, stdout=subprocess.PIPE, text=True, timeout=300).stdout.splitlines()


def want(name):
    return (HERE / name).read_text().splitlines()


def replay(work):
    got = lines(build(work, 'surfaces'))
    assert got == want('surfaces.gb10.txt'), [x for x in zip(want('surfaces.gb10.txt'), got) if x[0] != x[1]]
    print(f'{len(got)} lines of a GB10')


def identity(work):
    got = lines(build(work, 'identity'))
    assert got == want('identity.txt'), [x for x in zip(want('identity.txt'), got) if x[0] != x[1]]
    print(f'{len(got)} lines: the runtime and the shared table see the same objects')


def stops(work):
    done = subprocess.run([build(work, 'stops')], stderr=subprocess.PIPE, text=True, timeout=60)
    assert done.returncode < 0 and 'invalid or expired surface object' in done.stderr, done
    print('a kernel that uses an object over an array without cudaArraySurfaceLoadStore stops with its reason')


FAULTS = {  # changes of surface_objects.cpp, the program that notices, and its lines that must differ (None: it stops)
    'flags kept': (('  entry.resource.flags = 0;  // so it comes back\n', ''), 'surfaces', {'flags that come back'}),
    'no object without the flag': (('  if (!view_array(resource->res.array.array, &a)) return cudaErrorInvalidResourceHandle;\n',
                                    '  if (!view_array(resource->res.array.array, &a)) return cudaErrorInvalidResourceHandle;\n  if (!(a.flags & cudaArraySurfaceLoadStore)) return cudaErrorInvalidValue;\n'),
                                   'surfaces', {'an array without the flag'}),
    'destroy leaves it': (('  all.live.erase(object);\n', ''), 'identity', {'runtime destroyed 0, table asks 1; table destroyed 0, runtime asks 1, last 1'}),
    'the table records': (('resource->resType != cudaResourceTypeArray) return cudaErrorInvalidValue;',
                           'resource->resType != cudaResourceTypeArray) return emu::rt::record_error(cudaErrorInvalidValue);'), 'identity', {'table refuses 1, last 0'}),
    'layers as a volume': (('return a.extent.height ? cudaSurfaceType2DLayered : cudaSurfaceType1DLayered;', 'return a.extent.height ? cudaSurfaceType3D : cudaSurfaceType1DLayered;'), 'surfaces', None),
}


def faults(work):
    source = SOURCE.read_text()

    def one(item):
        i, (what, ((old, new), name, cases)) = item
        assert source.count(old) == 1, (what, source.count(old))
        here = work / str(i)
        here.mkdir()
        (here / 'surface_objects.cpp').write_text(source.replace(old, new))
        subprocess.run([sys.argv[2], *FLAGS, '-c', here / 'surface_objects.cpp', '-o', here / 'surface_objects.o'], check=True, timeout=300)
        program = build(here, name, here / 'surface_objects.o')  # in front of the library, which has its own
        expected = want('identity.txt' if name == 'identity' else 'surfaces.gb10.txt')
        if cases is None:
            done = subprocess.run([program], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=300)
            assert done.returncode < 0 and 'surface geometry mismatch' in done.stderr, (what, done)
            return f'{what}: stops'
        got = lines(program)
        differ = {line.split(':')[0] if name == 'surfaces' else line for line in expected if line not in got}
        assert cases <= differ and len(differ) < len(expected), (what, differ)
        return f'{what}: {len(differ)} of {len(expected)} lines differ'
    with ThreadPoolExecutor(3) as pool:
        print(*pool.map(one, enumerate(FAULTS.items())), sep='\n')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix='surface-objects-') as folder:
        {'replay': replay, 'identity': identity, 'stops': stops, 'faults': faults}[sys.argv[1]](Path(folder))
