# SPDX-License-Identifier: Apache-2.0
"""Verify installed free scalar FP8 NaN canonicalization and signed-zero raw words from a relocated install."""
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
        fp8_h = headers / 'include' / 'cuda_fp8.h'
        if not fp8_h.is_file():
            raise SystemExit(f'cuda_fp8.h missing from relocated installation: {fp8_h}')

        # 1. Build & run standalone relocated CMake consumer via find_package(cuda_emulator).
        csrc = td / 'consumer'
        cbld = td / 'consumer-build'
        csrc.mkdir()
        shutil.copy(HERE / 'nan_zero.cpp', csrc / 'nan_zero.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(small_float_nan_zero_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(nan_zero_consumer nan_zero.cpp)\n'
            'target_compile_options(nan_zero_consumer PRIVATE -Wall -Wextra -Werror)\n'
            'target_link_libraries(nan_zero_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        out = run([str(cbld / 'nan_zero_consumer')], env=env).stdout
        digest = sha256(out).hexdigest()
        if digest != golden:
            raise SystemExit(f'nan_zero_consumer output mismatch: got {digest}, expected {golden}')

        # 2. End-to-end negative controls on the disposable relocated installation.
        orig_h = fp8_h.read_text()

        # 2a. Wrong NaN canonicalization control: preserve sign bit on non-double NaNs (0xFF instead of 0x7F).
        mut_nan = orig_h.replace('if (M != 52) return 127;', 'if (M != 52) return sign | 127;', 1)
        if mut_nan == orig_h:
            raise SystemExit('failed to inject wrong-NaN-canonicalization control')
        fp8_h.write_text(mut_nan)
        try:
            run([cmake, '--build', str(cbld), '--target', 'nan_zero_consumer'], env=env)
            bad_out = run([str(cbld / 'nan_zero_consumer')], env=env).stdout
            if sha256(bad_out).hexdigest() == golden:
                raise SystemExit('relocated consumer accepted wrong NaN canonicalization mutation')
        finally:
            fp8_h.write_text(orig_h)

        # 2b. Lost-zero-sign control: drop sign bit when narrowed magnitude code is zero (-0.0 -> +0.0).
        mut_zero = orig_h.replace('return sign | code;', 'return code ? (sign | code) : 0;', 1)
        if mut_zero == orig_h:
            raise SystemExit('failed to inject lost-zero-sign control')
        fp8_h.write_text(mut_zero)
        try:
            run([cmake, '--build', str(cbld), '--target', 'nan_zero_consumer'], env=env)
            bad_out = run([str(cbld / 'nan_zero_consumer')], env=env).stdout
            if sha256(bad_out).hexdigest() == golden:
                raise SystemExit('relocated consumer accepted lost-zero-sign mutation')
        finally:
            fp8_h.write_text(orig_h)

    print('relocated scalar FP8 NaN/signed-zero consumer: 712 exact raw words match CUDA 13.5.79, wrong-NaN + lost-zero-sign controls rejected')


if __name__ == '__main__':
    main()
