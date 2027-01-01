# SPDX-License-Identifier: Apache-2.0
"""Replay CUDA 13.5.79 scalar FP8 UE5M3 conversions on a CPU, including bit-fault controls."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
golden = json.loads((root / 'gb10.json').read_text())
count = 65536
code_count = 256
row = struct.Struct('<18Q')


class ReplayMismatch(ValueError):
    """A well-formed replay disagrees with the GB10 reference."""


def replay(data, expected_signed=None):
    if len(data) != 12 * count + code_count * row.size:
        raise ValueError('wrong scalar capture length')
    signed = row.unpack_from(data, 12 * count)[17]
    if signed not in (0, 1):
        raise ValueError('bad char signedness')
    if expected_signed is not None and signed != expected_signed:
        raise ValueError('consumer did not use the requested char signedness')
    stream = bytearray(data)
    for code in range(code_count):
        pos = 12 * count + code * row.size
        v = row.unpack_from(data, pos)
        if v[17] != signed:
            raise ValueError(f'inconsistent char signedness at FP8 UE5M3 code {code}')
        if v[16] != v[6 if signed else 11]:
            raise ReplayMismatch(f'plain char mismatch for FP8 UE5M3 code {code}')
        if signed:
            struct.pack_into('<QQ', stream, pos + 16 * 8, v[11], 0)
    if sha256(stream).hexdigest() != golden['output_sha256']:
        raise ReplayMismatch('scalar output differs from GB10')


def generate_inputs(env=None):
    inputs = subprocess.check_output(
        [sys.executable, '-IB', root.parent / 'small_float/narrow.py', '--generate'], env=env)
    if sha256(inputs).hexdigest() != golden['input_sha256']:
        raise ValueError('inputs differ from the GB10 capture')
    return inputs


def check_specials(binary, env=None):
    lines = subprocess.check_output([binary], text=True, env=env).splitlines()
    if [list(map(int, line.split())) for line in lines] != golden['fp32_runs']:
        raise ValueError('FP32 special values differ from reference')


def check_build_tree(binary, specials, cxx, emu):
    for flags in ([], ['-D__CUDA_NO_FP8_CONVERSIONS__'], ['-D__CUDA_NO_FP8_CONVERSION_OPERATORS__']):
        subprocess.run([cxx, '-std=c++17', '-fsyntax-only', '-I', emu, '-I', Path(emu) / 'include',
                        *flags, root / 'types.cpp'], check=True)
    inputs = generate_inputs()
    data = subprocess.check_output([binary], input=inputs)
    replay(data)

    # One independent one-bit fault per constructor and conversion result (29 faults).
    for offset in [*range(12), *(12 * count + 8 * n for n in range(17))]:
        bad = bytearray(data)
        bad[offset] ^= 1
        try:
            replay(bad)
        except ValueError:
            continue
        raise ValueError(f'accepted a one-bit fault at byte {offset}')

    check_specials(specials)
    print('65536 constructor rows, 256 encodings, 33554432 FP32 specials, 29 bit faults rejected')


def check_installed(cxx, cmake, build, includedir, config):
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)
    inputs = generate_inputs(env)

    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        stage = work / 'stage'
        relocated = work / 'relocated'
        install = [cmake, '--install', build, '--prefix', '/package']
        if config:
            install.extend(['--config', config])
        subprocess.run(install, env=dict(env, DESTDIR=str(stage)), check=True)
        shutil.move(stage / 'package', relocated)

        include_path = Path(includedir)
        if include_path.is_absolute():
            include_path = include_path.relative_to('/package')
        header = (relocated / include_path / 'include/cuda_fp8.h').resolve()
        if not header.is_relative_to(relocated.resolve()) or not header.is_file():
            raise ValueError(f'cuda_fp8.h missing from relocated package: {header}')

        source = work / 'consumer'
        out = work / 'consumer-build'
        source.mkdir()
        for name in ('scalar.cpp', 'scalar.cu', 'specials.cpp'):
            shutil.copyfile(root / name, source / name)
        (source / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(ue5m3_consumer LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED PATHS "${CMAKE_PREFIX_PATH}" NO_DEFAULT_PATH)\n'
            'foreach(mode IN ITEMS signed unsigned)\n'
            '  add_executable(scalar_${mode} scalar.cpp)\n'
            '  target_link_libraries(scalar_${mode} PRIVATE cuda_emulator::cuda_emulator)\n'
            '  target_compile_options(scalar_${mode} PRIVATE -f${mode}-char)\n'
            'endforeach()\n'
            'add_executable(specials specials.cpp)\n'
            'target_link_libraries(specials PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(specials PRIVATE $<$<CONFIG:Debug>:-O2>)\n'
        )
        subprocess.run([cmake, '-S', source, '-B', out, f'-DCMAKE_CXX_COMPILER={cxx}',
                        f'-DCMAKE_PREFIX_PATH={relocated}', f'-DCMAKE_BUILD_TYPE={config or "Release"}'],
                       env=env, check=True)
        build_consumer = [cmake, '--build', out]
        subprocess.run(build_consumer + ['--parallel', '3'], env=env, check=True)
        for mode, signed in (('signed', 1), ('unsigned', 0)):
            data = subprocess.check_output([out / f'scalar_{mode}'], input=inputs, env=env)
            replay(data, expected_signed=signed)
        check_specials(out / 'specials', env)

        original = header.read_text()
        start = original.index('struct alignas(1) __nv_fp8_ue5m3 {')
        end = original.index('\n};', start)
        scalar_class = original[start:end]
        float_ctor = ('explicit __nv_fp8_ue5m3(float x) '
                      ': __x(__nv_cvt_float_to_ue5m3(x, __NV_SATFINITE, cudaRoundNearest)) {}')
        char_dispatch = 'return char(-1) < 0 ?'
        controls = (
            ('float constructor rounding', float_ctor, float_ctor.replace('cudaRoundNearest', 'cudaRoundZero')),
            ('plain char signedness', char_dispatch, 'return true ?'),
        )
        for label, good, bad in controls:
            if scalar_class.count(good) != 1:
                raise ValueError(f'cannot inject UE5M3 class fault: {label}')
            header.write_text(original[:start] + scalar_class.replace(good, bad) + original[end:])
            try:
                subprocess.run(build_consumer + ['--target', 'scalar_unsigned'], env=env, check=True)
                data = subprocess.check_output([out / 'scalar_unsigned'], input=inputs, env=env)
                replay(data, expected_signed=0)
            except ReplayMismatch as error:
                print(f'UE5M3 class fault rejected: {label} ({error})')
            else:
                raise ValueError(f'accepted UE5M3 class fault: {label}')
            finally:
                header.write_text(original)

    print('relocated UE5M3 scalar: 823296 bytes per char mode and 33554432 FP32 specials match GB10; '
          '2 class faults rejected')


if __name__ == '__main__':
    if sys.argv[1] == '--installed':
        check_installed(*sys.argv[2:])
    else:
        check_build_tree(*sys.argv[1:])
