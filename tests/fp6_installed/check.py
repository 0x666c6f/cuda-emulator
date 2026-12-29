# SPDX-License-Identifier: Apache-2.0
"""Verify all 53 merged cuda_fp6.h class declarations from a relocated installation."""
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
    code_count = 64
    if len(data) != 12 * count + code_count * row.size:
        raise ValueError('wrong scalar FP6 E3M2 capture length')
    signed = row.unpack_from(data, 12 * count)[17]
    if signed not in (0, 1):
        raise ValueError('bad char signedness')
    stream = bytearray(data)
    for code in range(code_count):
        pos = 12 * count + code * row.size
        v = row.unpack_from(data, pos)
        if v[17] != signed or v[16] != v[6 if signed else 11]:
            raise ValueError(f'plain char mismatch for FP6 E3M2 code {code}')
        if signed:
            struct.pack_into('<QQ', stream, pos + 16 * 8, v[11], 0)
    if sha256(stream).hexdigest() != golden['output_sha256']:
        raise ValueError('scalar FP6 E3M2 output differs from GB10')


def check_packed2_replay(data, golden):
    if len(data) != 65536 * 8 + 65536 * 20:
        raise ValueError('wrong packed2 FP6 E2M3 capture length')
    if sha256(data).hexdigest() != golden['output_sha256']:
        raise ValueError('packed2 FP6 E2M3 output differs from GB10')


def check_packed4_replay(data, golden):
    half_size = 65536 * 24 + 65536 * 20
    if len(data) != 2 * half_size:
        raise ValueError('wrong packed4 FP6 capture length')
    if sha256(data).hexdigest() != golden['output_sha256']:
        raise ValueError('packed4 FP6 output differs from GB10')


def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)

    scalar_golden = json.loads((TESTS / 'fp6_e3m2_scalar/gb10.json').read_text())
    packed2_golden = json.loads((TESTS / 'fp6x2_e2m3_packed/gb10.json').read_text())
    packed4_golden = json.loads((TESTS / 'fp6x4_packed/gb10.json').read_text())

    finite_inputs = run([sys.executable, '-IB', str(TESTS / 'small_float/finite.py'), '--generate'], env=env).stdout
    if sha256(finite_inputs).hexdigest() != scalar_golden['input_sha256']:
        raise SystemExit('finite.py input hash mismatch against fp6_e3m2_scalar')
    if sha256(finite_inputs).hexdigest() != packed2_golden['input_sha256']:
        raise SystemExit('finite.py input hash mismatch against fp6x2_e2m3_packed')

    narrow_inputs = run([sys.executable, '-IB', str(TESTS / 'small_float/narrow.py'), '--generate'], env=env).stdout
    if sha256(narrow_inputs).hexdigest() != packed4_golden['input_sha256']:
        raise SystemExit('narrow.py input hash mismatch against fp6x4_packed')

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
        fp6_h = headers / 'include' / 'cuda_fp6.h'
        if not fp6_h.is_file():
            raise SystemExit(f'cuda_fp6.h missing from relocated installation: {fp6_h}')

        # 1. Verify all 53 merged cuda_fp6.h class declarations in all 6 vector x guard modes.
        for extra in ([], ['-DCUDA_EMU_ENABLE_VECTORS']):
            for flags in ([], ['-D__CUDA_NO_FP6_CONVERSIONS__'], ['-D__CUDA_NO_FP6_CONVERSION_OPERATORS__']):
                run([cxx, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-fsyntax-only',
                     '-I', str(headers), '-I', str(headers / 'include'),
                     *extra, *flags, str(HERE / 'types.cpp')], env=env)

        # 2. Build & run standalone relocated CMake consumer via find_package(cuda_emulator).
        csrc = td / 'consumer'
        cbld = td / 'consumer-build'
        csrc.mkdir()
        shutil.copy(TESTS / 'fp6_e3m2_scalar/scalar.cu', csrc / 'scalar.cpp')
        shutil.copy(TESTS / 'fp6_e3m2_scalar/specials.cpp', csrc / 'specials.cpp')
        shutil.copy(TESTS / 'fp6x2_e2m3_packed/packed.cu', csrc / 'packed2.cpp')
        shutil.copy(TESTS / 'fp6x4_packed/packed.cu', csrc / 'packed4.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(fp6_relocated_consumer LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(fp6_scalar_consumer scalar.cpp)\n'
            'target_link_libraries(fp6_scalar_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'add_executable(fp6_specials_consumer specials.cpp)\n'
            'target_link_libraries(fp6_specials_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'add_executable(fp6x2_consumer packed2.cpp)\n'
            'target_link_libraries(fp6x2_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'add_executable(fp6x4_consumer packed4.cpp)\n'
            'target_link_libraries(fp6x4_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        scalar_out = run([str(cbld / 'fp6_scalar_consumer')], input_bytes=finite_inputs, env=env).stdout
        check_scalar_replay(scalar_out, scalar_golden)

        specials_lines = run([str(cbld / 'fp6_specials_consumer')], env=env).stdout.decode().splitlines()
        if [list(map(int, line.split())) for line in specials_lines] != scalar_golden['fp32_runs']:
            raise SystemExit('relocated scalar FP6 E3M2 specials differ from GB10')

        packed2_out = run([str(cbld / 'fp6x2_consumer')], input_bytes=finite_inputs, env=env).stdout
        check_packed2_replay(packed2_out, packed2_golden)

        packed4_out = run([str(cbld / 'fp6x4_consumer')], input_bytes=narrow_inputs, env=env).stdout
        check_packed4_replay(packed4_out, packed4_golden)

        # 3. Negative controls on the disposable relocated installation.
        orig_h = fp6_h.read_text()

        # 3a. Wrong-signature control on scalar __nv_fp6_e3m2(float -> const float&)
        mut_s = orig_h.replace('explicit __nv_fp6_e3m2(float x)', 'explicit __nv_fp6_e3m2(const float& x)', 1)
        if mut_s == orig_h:
            raise SystemExit('failed to inject scalar wrong-signature control')
        fp6_h.write_text(mut_s)
        try:
            run([cxx, '-std=c++17', '-fsyntax-only', '-I', str(headers), '-I', str(headers / 'include'),
                 str(HERE / 'types.cpp')], expect_ok=False, env=env)
        finally:
            fp6_h.write_text(orig_h)

        # 3b. Wrong-signature control on packed __nv_fp6x2_e2m3 (drop const on operator float2())
        idx2 = orig_h.index('struct alignas(2) __nv_fp6x2_e2m3')
        mut_p2 = orig_h[:idx2] + orig_h[idx2:].replace('explicit operator float2() const', 'explicit operator float2()', 1)
        if mut_p2 == orig_h:
            raise SystemExit('failed to inject packed2 wrong-signature control')
        fp6_h.write_text(mut_p2)
        try:
            run([cxx, '-std=c++17', '-fsyntax-only', '-I', str(headers), '-I', str(headers / 'include'),
                 str(HERE / 'types.cpp')], expect_ok=False, env=env)
        finally:
            fp6_h.write_text(orig_h)

        # 3c. Wrong-signature control on packed __nv_fp6x4_e3m2 (drop const on operator float4())
        idx4 = orig_h.index('struct alignas(4) __nv_fp6x4_e3m2')
        mut_p4 = orig_h[:idx4] + orig_h[idx4:].replace('explicit operator float4() const', 'explicit operator float4()', 1)
        if mut_p4 == orig_h:
            raise SystemExit('failed to inject packed4 wrong-signature control')
        fp6_h.write_text(mut_p4)
        try:
            run([cxx, '-std=c++17', '-fsyntax-only', '-I', str(headers), '-I', str(headers / 'include'),
                 str(HERE / 'types.cpp')], expect_ok=False, env=env)
        finally:
            fp6_h.write_text(orig_h)

        # 3d. End-to-end swapped-lane control on packed __nv_fp6x2_e2m3(__half2 x)
        mut_lane2 = orig_h[:idx2] + orig_h[idx2:].replace(
            '{__half_as_ushort(x.x), __half_as_ushort(x.y)}',
            '{__half_as_ushort(x.y), __half_as_ushort(x.x)}',
            1,
        )
        if mut_lane2 == orig_h:
            raise SystemExit('failed to inject packed2 swapped-lane control')
        fp6_h.write_text(mut_lane2)
        try:
            run([cmake, '--build', str(cbld), '--target', 'fp6x2_consumer'], env=env)
            bad_out2 = run([str(cbld / 'fp6x2_consumer')], input_bytes=finite_inputs, env=env).stdout
            try:
                check_packed2_replay(bad_out2, packed2_golden)
            except ValueError:
                pass
            else:
                raise SystemExit('relocated consumer accepted swapped-lane packed2 mutation')
        finally:
            fp6_h.write_text(orig_h)

        # 3e. End-to-end swapped-lane control on packed __nv_fp6x4_e3m2(float4 f)
        mut_lane4 = orig_h[:idx4] + orig_h[idx4:].replace('float2{f.x, f.y}', 'float2{f.y, f.x}', 1)
        if mut_lane4 == orig_h:
            raise SystemExit('failed to inject packed4 swapped-lane control')
        fp6_h.write_text(mut_lane4)
        try:
            run([cmake, '--build', str(cbld), '--target', 'fp6x4_consumer'], env=env)
            bad_out4 = run([str(cbld / 'fp6x4_consumer')], input_bytes=narrow_inputs, env=env).stdout
            try:
                check_packed4_replay(bad_out4, packed4_golden)
            except ValueError:
                pass
            else:
                raise SystemExit('relocated consumer accepted swapped-lane packed4 mutation')
        finally:
            fp6_h.write_text(orig_h)

    print('relocated cuda_fp6.h consumer: 53/53 declarations (6 modes), GB10 scalar + specials + packed2 + packed4 replays, 3 signature + 2 swapped-lane controls rejected')


if __name__ == '__main__':
    main()
