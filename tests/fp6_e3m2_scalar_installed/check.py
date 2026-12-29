# SPDX-License-Identifier: Apache-2.0
"""Standalone relocated-consumer behavioral replay for scalar __nv_fp6_e3m2 against its retained GB10 golden."""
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


def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)

    golden = json.loads((TESTS / 'fp6_e3m2_scalar/gb10.json').read_text())
    inputs = run([sys.executable, '-IB', str(TESTS / 'small_float/finite.py'), '--generate'], env=env).stdout
    if sha256(inputs).hexdigest() != golden['input_sha256']:
        raise SystemExit('finite.py input hash mismatch against fp6_e3m2_scalar')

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

        # 1. Build & run standalone relocated CMake consumer via find_package(cuda_emulator).
        csrc = td / 'consumer'
        cbld = td / 'consumer-build'
        csrc.mkdir()
        shutil.copy(TESTS / 'fp6_e3m2_scalar/scalar.cu', csrc / 'scalar.cpp')
        shutil.copy(TESTS / 'fp6_e3m2_scalar/specials.cpp', csrc / 'specials.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(fp6_e3m2_scalar_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(fp6_e3m2_scalar_consumer scalar.cpp)\n'
            'target_link_libraries(fp6_e3m2_scalar_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'add_executable(fp6_e3m2_specials_consumer specials.cpp)\n'
            'target_link_libraries(fp6_e3m2_specials_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(fp6_e3m2_specials_consumer PRIVATE $<$<CONFIG:Debug>:-O2>)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        scalar_out = run([str(cbld / 'fp6_e3m2_scalar_consumer')], input_bytes=inputs, env=env).stdout
        check_scalar_replay(scalar_out, golden)

        specials_lines = run([str(cbld / 'fp6_e3m2_specials_consumer')], env=env).stdout.decode().splitlines()
        if [list(map(int, line.split())) for line in specials_lines] != golden['fp32_runs']:
            raise SystemExit('relocated scalar FP6 E3M2 specials differ from GB10')

        # 2. End-to-end injected fault controls on the disposable relocated installation.
        orig_h = fp6_h.read_text()
        idx = orig_h.index('struct __nv_fp6_e3m2')

        # 2a. Rounding fault control: cudaRoundNearest -> cudaRoundZero in __nv_fp6_e3m2(float)
        target_round = 'explicit __nv_fp6_e3m2(float x) : __x(__nv_cvt_float_to_fp6(x, __NV_E3M2, cudaRoundNearest)) {}'
        mut_round = orig_h[:idx] + orig_h[idx:].replace(
            target_round,
            'explicit __nv_fp6_e3m2(float x) : __x(__nv_cvt_float_to_fp6(x, __NV_E3M2, cudaRoundZero)) {}',
            1,
        )
        if mut_round == orig_h:
            raise SystemExit('failed to inject scalar FP6 E3M2 rounding fault control')
        fp6_h.write_text(mut_round)
        try:
            run([cmake, '--build', str(cbld), '--target', 'fp6_e3m2_scalar_consumer'], env=env)
            bad_out = run([str(cbld / 'fp6_e3m2_scalar_consumer')], input_bytes=inputs, env=env).stdout
            try:
                check_scalar_replay(bad_out, golden)
            except ValueError:
                pass
            else:
                raise SystemExit('relocated consumer accepted cudaRoundZero scalar FP6 E3M2 mutation')
        finally:
            fp6_h.write_text(orig_h)

        # 2b. Signed-zero widening fault: operator bool() checks (__x != 0u) instead of ((__x & 0x1Fu) != 0u)
        target_bool = 'explicit operator bool() const { return (__x & 0x1Fu) != 0u; }'
        mut_bool = orig_h[:idx] + orig_h[idx:].replace(
            target_bool,
            'explicit operator bool() const { return __x != 0u; }',
            1,
        )
        if mut_bool == orig_h:
            raise SystemExit('failed to inject scalar FP6 E3M2 operator bool() fault control')
        fp6_h.write_text(mut_bool)
        try:
            run([cmake, '--build', str(cbld), '--target', 'fp6_e3m2_scalar_consumer'], env=env)
            bad_out = run([str(cbld / 'fp6_e3m2_scalar_consumer')], input_bytes=inputs, env=env).stdout
            try:
                check_scalar_replay(bad_out, golden)
            except ValueError:
                pass
            else:
                raise SystemExit('relocated consumer accepted wrong operator bool() scalar FP6 E3M2 mutation')
        finally:
            fp6_h.write_text(orig_h)

    print('relocated scalar __nv_fp6_e3m2 consumer: 795648 GB10 bytes + 33554432 FP32 specials exact, 2 behavioral faults rejected')


if __name__ == '__main__':
    main()
