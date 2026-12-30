# SPDX-License-Identifier: Apache-2.0
"""Verify all 37 merged cuda_fp4.h class declarations from a relocated installation."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent


def run(cmd, *, expect_ok=True, input_bytes=None, env=None):
    r = subprocess.run(cmd, input=input_bytes, capture_output=True, env=env)
    if expect_ok and r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}): {cmd}\n{r.stderr.decode(errors='replace')}")
    if not expect_ok and r.returncode == 0:
        raise SystemExit(f"command unexpectedly succeeded: {cmd}")
    return r


def check_scalar_replay(data, golden):
    row = struct.Struct('<18Q')
    count = 65536
    if len(data) != 12 * count + 16 * row.size:
        raise ValueError('wrong scalar capture length')
    signed = row.unpack_from(data, 12 * count)[17]
    if signed not in (0, 1):
        raise ValueError('bad char signedness')
    stream = bytearray(data)
    for code in range(16):
        pos = 12 * count + code * row.size
        v = row.unpack_from(data, pos)
        if v[17] != signed or v[16] != v[6 if signed else 11]:
            raise ValueError(f'plain char mismatch for FP4 code {code}')
        if signed:
            struct.pack_into('<QQ', stream, pos + 16 * 8, v[11], 0)
    if sha256(stream).hexdigest() != golden['output_sha256']:
        raise ValueError('scalar FP4 output differs from GB10')


def check_packed4_replay(data, golden):
    if len(data) != 65536 * 12 + 65536 * 20:
        raise ValueError('wrong packed4 capture length')
    if sha256(data).hexdigest() != golden['output_sha256']:
        raise ValueError('packed4 FP4 output differs from GB10')


def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)

    scalar_golden = json.loads((TESTS / 'fp4_scalar/gb10.json').read_text())
    packed4_golden = json.loads((TESTS / 'fp4x4_packed/gb10.json').read_text())
    inputs = run([sys.executable, '-IB', str(TESTS / 'small_float/finite.py'), '--generate'], env=env).stdout
    if sha256(inputs).hexdigest() != scalar_golden['input_sha256']:
        raise SystemExit('finite.py input hash mismatch')

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        stage = td / 'stage'
        run([cmake, '--install', build, '--prefix', '/package'] +
            (['--config', config] if config else []),
            env=dict(env, DESTDIR=str(stage)))

        # Relocate the installed package to a fresh prefix so no build-tree paths remain.
        reloc = td / 'relocated'
        shutil.move(str(stage / 'package'), str(reloc))
        headers = (reloc / Path(includedir).relative_to('/package') if str(includedir).startswith('/package')
                   else reloc / includedir).resolve()
        if reloc.resolve() not in headers.parents and headers != reloc.resolve():
            raise SystemExit(f'unexpected installed header root: {headers}')
        fp4_h = headers / 'include' / 'cuda_fp4.h'
        if not fp4_h.is_file():
            raise SystemExit(f'cuda_fp4.h missing from relocated installation: {fp4_h}')

        # 1. Verify all 37 merged cuda_fp4.h class declarations in all 6 vector x guard modes.
        for extra in ([], ['-DCUDA_EMU_ENABLE_VECTORS']):
            for flags in ([], ['-D__CUDA_NO_FP4_CONVERSIONS__'], ['-D__CUDA_NO_FP4_CONVERSION_OPERATORS__']):
                run([cxx, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-fsyntax-only',
                     '-I', str(headers), '-I', str(headers / 'include'),
                     *extra, *flags, str(HERE / 'types.cpp')], env=env)

        # 2. Build & run standalone relocated CMake consumer via find_package(cuda_emulator).
        csrc = td / 'consumer'
        cbld = td / 'consumer-build'
        csrc.mkdir()
        shutil.copy(TESTS / 'fp4_scalar/scalar.cu', csrc / 'scalar.cpp')
        shutil.copy(TESTS / 'fp4x4_packed/packed.cu', csrc / 'packed.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(fp4_relocated_consumer LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(fp4_scalar_consumer scalar.cpp)\n'
            'target_link_libraries(fp4_scalar_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'add_executable(fp4x4_consumer packed.cpp)\n'
            'target_link_libraries(fp4x4_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        scalar_out = run([str(cbld / 'fp4_scalar_consumer')], input_bytes=inputs, env=env).stdout
        check_scalar_replay(scalar_out, scalar_golden)
        packed4_out = run([str(cbld / 'fp4x4_consumer')], input_bytes=inputs, env=env).stdout
        check_packed4_replay(packed4_out, packed4_golden)

        # 3. Negative controls on the disposable relocated installation.
        orig_h = fp4_h.read_text()

        # 3a. Wrong-signature control on scalar __nv_fp4_e2m1(float -> const float&)
        mut_s = orig_h.replace('explicit __nv_fp4_e2m1(float x)', 'explicit __nv_fp4_e2m1(const float& x)', 1)
        if mut_s == orig_h:
            raise SystemExit('failed to inject scalar wrong-signature control')
        fp4_h.write_text(mut_s)
        try:
            run([cxx, '-std=c++17', '-fsyntax-only', '-I', str(headers), '-I', str(headers / 'include'),
                 str(HERE / 'types.cpp')], expect_ok=False, env=env)
        finally:
            fp4_h.write_text(orig_h)

        # 3b. Wrong-signature control on packed __nv_fp4x4_e2m1 (drop const on operator float4())
        idx4 = orig_h.index('struct alignas(2) __nv_fp4x4_e2m1')
        mut_p = orig_h[:idx4] + orig_h[idx4:].replace('explicit operator float4() const', 'explicit operator float4()', 1)
        if mut_p == orig_h:
            raise SystemExit('failed to inject packed4 wrong-signature control')
        fp4_h.write_text(mut_p)
        try:
            run([cxx, '-std=c++17', '-fsyntax-only', '-I', str(headers), '-I', str(headers / 'include'),
                 str(HERE / 'types.cpp')], expect_ok=False, env=env)
        finally:
            fp4_h.write_text(orig_h)

        # 3c. Swapped-lane control on packed __nv_fp4x4_e2m1(float4 f)
        mut_lane = orig_h[:idx4] + orig_h[idx4:].replace('float2{f.x, f.y}', 'float2{f.y, f.x}', 1)
        if mut_lane == orig_h:
            raise SystemExit('failed to inject packed4 swapped-lane control')
        fp4_h.write_text(mut_lane)
        try:
            run([cmake, '--build', str(cbld), '--target', 'fp4x4_consumer'], env=env)
            bad_out = run([str(cbld / 'fp4x4_consumer')], input_bytes=inputs, env=env).stdout
            try:
                check_packed4_replay(bad_out, packed4_golden)
            except ValueError:
                pass
            else:
                raise SystemExit('relocated consumer accepted swapped-lane packed4 mutation')
        finally:
            fp4_h.write_text(orig_h)

    print('relocated cuda_fp4.h consumer: 37/37 declarations (6 modes), GB10 scalar + packed4 replays, 2 signature + 1 swapped-lane controls rejected')


if __name__ == '__main__':
    main()
