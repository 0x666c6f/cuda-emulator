# SPDX-License-Identifier: Apache-2.0
"""Standalone relocated-consumer behavioral replay for scalar __nv_fp8_e8m0 against its retained GB10 golden."""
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
    code_count = 256
    if len(data) != 12 * count + code_count * row.size:
        raise ValueError('wrong scalar FP8 E8M0 capture length')
    signed = row.unpack_from(data, 12 * count)[17]
    if signed not in (0, 1):
        raise ValueError('bad char signedness')
    stream = bytearray(data)
    for code in range(code_count):
        pos = 12 * count + code * row.size
        v = row.unpack_from(data, pos)
        if v[17] != signed or v[16] != v[6 if signed else 11]:
            raise ValueError(f'plain char mismatch for FP8 E8M0 code {code}')
        if signed:
            struct.pack_into('<QQ', stream, pos + 16 * 8, v[11], 0)
    if sha256(stream).hexdigest() != golden['output_sha256']:
        raise ValueError('scalar FP8 E8M0 output differs from GB10')


def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)

    golden = json.loads((TESTS / 'fp8_e8m0_scalar/gb10.json').read_text())
    inputs = run([sys.executable, '-IB', str(TESTS / 'small_float/narrow.py'), '--generate'], env=env).stdout
    if sha256(inputs).hexdigest() != golden['input_sha256']:
        raise SystemExit('narrow.py input hash mismatch against fp8_e8m0_scalar')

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
        fp8_h = headers / 'include' / 'cuda_fp8.h'
        if not fp8_h.is_file():
            raise SystemExit(f'cuda_fp8.h missing from relocated installation: {fp8_h}')

        # 1. Build & run standalone relocated CMake consumer via find_package(cuda_emulator).
        csrc = td / 'consumer'
        cbld = td / 'consumer-build'
        csrc.mkdir()
        shutil.copy(TESTS / 'fp8_e8m0_scalar/scalar.cu', csrc / 'scalar.cpp')
        shutil.copy(TESTS / 'fp8_e8m0_scalar/specials.cpp', csrc / 'specials.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(fp8_e8m0_scalar_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(fp8_e8m0_scalar_consumer scalar.cpp)\n'
            'target_link_libraries(fp8_e8m0_scalar_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'add_executable(fp8_e8m0_specials_consumer specials.cpp)\n'
            'target_link_libraries(fp8_e8m0_specials_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(fp8_e8m0_specials_consumer PRIVATE $<$<CONFIG:Debug>:-O2>)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        scalar_out = run([str(cbld / 'fp8_e8m0_scalar_consumer')], input_bytes=inputs, env=env).stdout
        check_scalar_replay(scalar_out, golden)

        specials_lines = run([str(cbld / 'fp8_e8m0_specials_consumer')], env=env).stdout.decode().splitlines()
        if [list(map(int, line.split())) for line in specials_lines] != golden['fp32_runs']:
            raise SystemExit('relocated scalar FP8 E8M0 specials differ from GB10')

        # 2. End-to-end injected conversion error controls on the disposable relocated installation.
        orig_h = fp8_h.read_text()
        idx = orig_h.index('struct __nv_fp8_e8m0')

        # 2a. Wrong-rounding constructor control: cudaRoundPosInf -> cudaRoundZero in __nv_fp8_e8m0(float)
        target_round = 'explicit __nv_fp8_e8m0(float x) : __x(__nv_cvt_float_to_e8m0(x, __NV_SATFINITE, cudaRoundPosInf)) {}'
        mut_round = orig_h[:idx] + orig_h[idx:].replace(
            target_round,
            'explicit __nv_fp8_e8m0(float x) : __x(__nv_cvt_float_to_e8m0(x, __NV_SATFINITE, cudaRoundZero)) {}',
            1,
        )
        if mut_round == orig_h:
            raise SystemExit('failed to inject scalar E8M0 wrong-rounding conversion error')
        fp8_h.write_text(mut_round)
        try:
            run([cmake, '--build', str(cbld), '--target', 'fp8_e8m0_scalar_consumer'], env=env)
            bad_out = run([str(cbld / 'fp8_e8m0_scalar_consumer')], input_bytes=inputs, env=env).stdout
            try:
                check_scalar_replay(bad_out, golden)
            except ValueError:
                pass
            else:
                raise SystemExit('relocated consumer accepted wrong-rounding scalar E8M0 mutation')
        finally:
            fp8_h.write_text(orig_h)

        # 2b. Widening conversion error control: operator bool() returns (__x != 0u) instead of true
        target_bool = 'explicit operator bool() const { return true; }'
        mut_bool = orig_h[:idx] + orig_h[idx:].replace(
            target_bool,
            'explicit operator bool() const { return __x != 0u; }',
            1,
        )
        if mut_bool == orig_h:
            raise SystemExit('failed to inject scalar E8M0 operator bool() conversion error')
        fp8_h.write_text(mut_bool)
        try:
            run([cmake, '--build', str(cbld), '--target', 'fp8_e8m0_scalar_consumer'], env=env)
            bad_out = run([str(cbld / 'fp8_e8m0_scalar_consumer')], input_bytes=inputs, env=env).stdout
            try:
                check_scalar_replay(bad_out, golden)
            except ValueError:
                pass
            else:
                raise SystemExit('relocated consumer accepted wrong operator bool() scalar E8M0 mutation')
        finally:
            fp8_h.write_text(orig_h)

    print('relocated scalar __nv_fp8_e8m0 consumer: 823296 GB10 bytes + 33554432 FP32 specials exact, 2 conversion faults rejected')


if __name__ == '__main__':
    main()
