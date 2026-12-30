# SPDX-License-Identifier: Apache-2.0
"""Verify by-value cross-TU transport of all 5 merged scalar FP4/FP6/FP8 classes from a relocated install."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def run(cmd, *, expect_ok=True, env=None):
    r = subprocess.run(cmd, capture_output=True, env=env)
    if expect_ok and r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}): {cmd}\n{r.stderr.decode(errors='replace')}")
    if not expect_ok and r.returncode == 0:
        raise SystemExit(f"command unexpectedly succeeded: {cmd}")
    return r


def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)

    golden = json.loads((HERE / 'golden.json').read_text())['output_sha256']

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
        fp8_h = headers / 'include' / 'cuda_fp8.h'
        for h in (headers / 'include' / 'cuda_fp4.h', fp6_h, fp8_h):
            if not h.is_file():
                raise SystemExit(f'missing installed header: {h}')

        # 1. Build & run standalone relocated two-TU CMake consumer (default + CUDA_EMU_ENABLE_VECTORS).
        csrc = td / 'consumer'
        cbld = td / 'consumer-build'
        csrc.mkdir()
        shutil.copy(HERE / 'tu_scalar_make.cpp', csrc / 'tu_scalar_make.cpp')
        shutil.copy(HERE / 'tu_scalar_check.cpp', csrc / 'tu_scalar_check.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(small_float_scalar_abi_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(scalar_abi_default tu_scalar_make.cpp tu_scalar_check.cpp)\n'
            'target_compile_options(scalar_abi_default PRIVATE -Wall -Wextra -Werror)\n'
            'target_link_libraries(scalar_abi_default PRIVATE cuda_emulator::cuda_emulator)\n'
            'add_executable(scalar_abi_vectors tu_scalar_make.cpp tu_scalar_check.cpp)\n'
            'target_compile_definitions(scalar_abi_vectors PRIVATE CUDA_EMU_ENABLE_VECTORS)\n'
            'target_compile_options(scalar_abi_vectors PRIVATE -Wall -Wextra -Werror)\n'
            'target_link_libraries(scalar_abi_vectors PRIVATE cuda_emulator::cuda_emulator)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        for target in ('scalar_abi_default', 'scalar_abi_vectors'):
            out = run([str(cbld / target)], env=env).stdout
            digest = sha256(out).hexdigest()
            if digest != golden:
                raise SystemExit(f'{target} output mismatch: got {digest}, expected {golden}')

        # 2. End-to-end wrong-value negative controls on the disposable relocated installation.
        # 2a. Constructor wrong-value control (cuda_fp6.h): cudaRoundNearest -> cudaRoundZero in __nv_fp6_e3m2(float)
        orig_fp6 = fp6_h.read_text()
        idx6 = orig_fp6.index('struct __nv_fp6_e3m2')
        target_round = 'explicit __nv_fp6_e3m2(float x) : __x(__nv_cvt_float_to_fp6(x, __NV_E3M2, cudaRoundNearest)) {}'
        mut_fp6 = orig_fp6[:idx6] + orig_fp6[idx6:].replace(
            target_round,
            'explicit __nv_fp6_e3m2(float x) : __x(__nv_cvt_float_to_fp6(x, __NV_E3M2, cudaRoundZero)) {}',
            1,
        )
        if mut_fp6 == orig_fp6:
            raise SystemExit('failed to inject scalar constructor wrong-value control')
        fp6_h.write_text(mut_fp6)
        try:
            run([cmake, '--build', str(cbld), '--target', 'scalar_abi_default'], env=env)
            bad_out = run([str(cbld / 'scalar_abi_default')], env=env).stdout
            if sha256(bad_out).hexdigest() == golden:
                raise SystemExit('relocated scalar-ABI consumer accepted cudaRoundZero mutation')
        finally:
            fp6_h.write_text(orig_fp6)

        # 2b. Widening wrong-value control (cuda_fp8.h): operator bool() returns (__x != 0u) instead of true in __nv_fp8_e8m0
        orig_fp8 = fp8_h.read_text()
        idx8 = orig_fp8.index('struct __nv_fp8_e8m0')
        mut_fp8 = orig_fp8[:idx8] + orig_fp8[idx8:].replace(
            'explicit operator bool() const { return true; }',
            'explicit operator bool() const { return __x != 0u; }',
            1,
        )
        if mut_fp8 == orig_fp8:
            raise SystemExit('failed to inject scalar widening wrong-value control')
        fp8_h.write_text(mut_fp8)
        try:
            run([cmake, '--build', str(cbld), '--target', 'scalar_abi_default'], env=env)
            bad_out = run([str(cbld / 'scalar_abi_default')], env=env).stdout
            if sha256(bad_out).hexdigest() == golden:
                raise SystemExit('relocated scalar-ABI consumer accepted wrong operator bool() mutation')
        finally:
            fp8_h.write_text(orig_fp8)

    print('relocated scalar-ABI consumer: 5 scalar FP4/FP6/FP8 classes exact across 2 TUs (default + vectors), 2 wrong-value controls rejected')


if __name__ == '__main__':
    main()
