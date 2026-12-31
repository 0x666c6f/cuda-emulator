# SPDX-License-Identifier: Apache-2.0
"""Compares cuDeviceGetByPCIBusId and cuDeviceGetPCIBusId of the installed package with CUDA 13.5. See README.md."""
import difflib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / 'emu'
RECORD = HERE / 'cuda-13.5.txt'
FUNCTIONS = ('cuDeviceGetByPCIBusId', 'cuDeviceGetPCIBusId')
LANGUAGES = (('c11', 'c'), ('c++17', 'c++'))
ORDERS = ('DRIVER_FIRST', 'RUNTIME_FIRST')
ENV = {k: v for k, v in os.environ.items() if k not in ('CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH')} | {'LC_ALL': 'C'}


def require(condition, message):
    if not condition:
        raise SystemExit(f'FAIL: {message}')


def run(*command):
    return subprocess.run([str(c) for c in command], env=ENV, text=True, capture_output=True)


def compile_probe(cxx, headers, language, order, *options):
    """The probe against one set of headers, which must come from there and never from the source tree."""
    standard, name = language
    done = run(cxx, '-x', name, f'-std={standard}', f'-D{order}', '-H', *options, '-I', headers, '-I', headers.parent, HERE / 'probe.c')
    read = [Path(p).resolve() for p in re.findall(r'(?m)^\.+ (.+)$', done.stderr)]
    done.stderr = re.sub(r'(?m)^\.+ .+\n|^Multiple include guards may be useful for:\n(?:/.*\n)*', '', done.stderr)
    for header in ('cuda.h', 'cuda_runtime_api.h'):
        require((headers / header).resolve() in read, f'{header} was not read from {headers}\n{done.stderr}')
    require(not any(EMU in p.parents for p in read), f'a header of the source tree was read\n{done.stderr}')
    return done


def report(cxx, headers, language, order):
    """What the compiler says of the two functions: types without typedef names, names for the linker, sizes."""
    types = compile_probe(cxx, headers, language, order, '-DTYPES', '-fsyntax-only').stderr
    found = re.findall(r"(?:warning|error): .* from (?:pointer type )?'([^']*)'(?: \{aka '([^']*)'\})?", types)
    require(len(found) == 2, f'{language[0]} {order}: the compiler did not name two types\n{types}')
    values = compile_probe(cxx, headers, language, order, '-DVALUES', '-S', '-o', '-')
    require(values.returncode == 0, f'{language[0]} {order}: no link names\n{values.stderr}')
    value = dict(re.findall(r'(?m)^((?:link|size)_\w+):\n\s+\.(?:xword|quad)\s+(\S+)$', values.stdout))
    require(len(value) == 4, f'{language[0]} {order}: link names or sizes not found\n{values.stdout}')
    lines = [f'{f} type {" ".join((aka or spelled).split())}' for f, (spelled, aka) in zip(FUNCTIONS, found)]
    lines += [f'{f} links to {value[k]}' for f, k in zip(FUNCTIONS, ('link_get_by', 'link_get'))]
    lines += [f'CUresult has {value["size_result"]} bytes', f'CUdevice has {value["size_device"]} bytes']
    return ''.join(f'{language[0]}: {line}\n' for line in lines)


def signatures(cxx, headers, name):
    """The signatures written in the probe compile, and the same with swapped arguments do not, for that reason alone."""
    for language in LANGUAGES:
        for order in ORDERS:
            done = compile_probe(cxx, headers, language, order, '-fsyntax-only')
            require(done.returncode == 0, f'{name} {language[0]} {order}: signatures refused\n{done.stderr}')
            done = compile_probe(cxx, headers, language, order, '-DSWAPPED', '-fsyntax-only')
            errors = re.findall(r'error: static assertion failed: "?([^"\n]*)', done.stderr)
            require(done.returncode != 0 and done.stderr.count('error: ') == 2 and errors == [f'signature of {f}' for f in FUNCTIONS],
                    f'{name} {language[0]} {order}: swapped arguments not refused as expected\n{done.stderr}')
    print(f'{name}: 4 of 4 signatures accepted, 4 of 4 with swapped arguments refused')


def compare(cxx, headers, name):
    recorded = RECORD.read_text()
    for order in ORDERS:
        seen = ''.join(report(cxx, headers, language, order) for language in LANGUAGES)
        diff = ''.join(difflib.unified_diff(recorded.splitlines(True), seen.splitlines(True), RECORD.name, f'{name} {order}'))
        require(seen == recorded, f'{name} {order} differs from the record\n{diff}')
    print(f'{name}: types, link names and sizes equal to {RECORD.name} in C11 and C++17, both header orders')


def toolkit(explicit):
    """The include folder of a CUDA 13.5 toolkit, or None."""
    for path in [explicit] if explicit else ['/usr/local/cuda-13.5/include', '/usr/local/cuda/include']:
        header = Path(path, 'cuda.h')
        if header.is_file() and re.search(r'(?m)^#define CUDA_VERSION 13050$', header.read_text(errors='replace')):
            return Path(path).resolve()
    require(not explicit, f'no CUDA 13.5 headers in {explicit}')
    return None


def main(cxx, nm, cmake, build, config, cuda=None):
    with tempfile.TemporaryDirectory() as work:
        first, moved = Path(work, 'first'), Path(work, 'moved package')
        done = run(cmake, '--install', build, '--prefix', first, *(['--config', config] if config else []))
        require(done.returncode == 0, f'install\n{done.stdout}{done.stderr}')
        first.rename(moved)
        headers = [p.parent for p in moved.rglob('cuda.h')]
        require(len(headers) == 1, f'one cuda.h expected in the package, found {len(headers)}')
        compare(cxx, headers[0], 'installed package')
        signatures(cxx, headers[0], 'installed package')

        done = run(nm, '-g', '--defined-only', *moved.rglob('*.a'))
        require(done.returncode == 0, f'nm\n{done.stderr}')
        defined = set(re.findall(r'(?m)^\S+ T (\S+)$', done.stdout))
        names = set(re.findall(r'(?m) links to (\S+)$', RECORD.read_text()))
        require(names and names <= defined, f'the installed libraries do not define {sorted(names - defined)}')
        print('installed package: its libraries define ' + ' and '.join(sorted(names)))

    headers = toolkit(cuda)
    if headers:
        compare(cxx, headers, 'CUDA 13.5 headers')
        signatures(cxx, headers, 'CUDA 13.5 headers')
        print('PASS: installed package and CUDA 13.5 headers, both against the record')
    else:
        print('PASS: installed package against the record. NOT RUN: CUDA 13.5 headers, none on this machine')


if __name__ == '__main__':
    main(*sys.argv[1:])
