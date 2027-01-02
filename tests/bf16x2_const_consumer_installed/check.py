# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-consumer check for const __nv_bfloat162 overloads and small-float conversions at signed-zero boundaries."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def run(cmd, *, env=None):
    r = subprocess.run(cmd, capture_output=True, env=env)
    if r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}): {cmd}\n{r.stderr.decode(errors='replace')}")
    return r


def verify_output(stdout_bytes, golden):
    lines = stdout_bytes.decode().splitlines()
    if len(lines) != golden['line_count']:
        raise ValueError(f"expected {golden['line_count']} lines, got {len(lines)}")
    digest = sha256(stdout_bytes).hexdigest()
    if digest != golden['output_sha256']:
        raise ValueError(f"digest mismatch: got {digest}, expected {golden['output_sha256']}")


def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)

    golden = json.loads((HERE / 'golden.json').read_text())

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
        fp16_class_h = headers / 'fp16_class.h'
        fp8_h = headers / 'include' / 'cuda_fp8.h'
        if not fp16_class_h.is_file() or not fp8_h.is_file():
            raise SystemExit(f'expected headers missing from relocated installation: {headers}')

        csrc = td / 'consumer'
        cbld = td / 'consumer-build'
        csrc.mkdir()
        shutil.copy(HERE / 'check.cpp', csrc / 'check.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(bf16x2_const_consumer_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(bf16x2_const_default check.cpp)\n'
            'target_link_libraries(bf16x2_const_default PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_definitions(bf16x2_const_default PRIVATE CUDA_EMU_ENABLE_HALF_CLASSES)\n'
            'target_compile_options(bf16x2_const_default PRIVATE -Wall -Wextra -Werror)\n'
            'add_executable(bf16x2_const_vectors check.cpp)\n'
            'target_link_libraries(bf16x2_const_vectors PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_definitions(bf16x2_const_vectors PRIVATE CUDA_EMU_ENABLE_HALF_CLASSES CUDA_EMU_ENABLE_VECTORS)\n'
            'target_compile_options(bf16x2_const_vectors PRIVATE -Wall -Wextra -Werror)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        for target in ('bf16x2_const_default', 'bf16x2_const_vectors'):
            out = run([str(cbld / target)], env=env).stdout
            verify_output(out, golden)

        # Negative wrong-lane controls on the disposable relocated installation.
        controls = [
            (
                'bf162-raw-lane-swap',
                fp16_class_h,
                'operator T2##_raw() const { return {x.code, y.code}; }',
                'operator T2##_raw() const { return {y.code, x.code}; }',
            ),
            (
                'bf162-ctor-lane-swap',
                fp16_class_h,
                'T2(const T2##_raw& r) : x(T##_raw{r.x}), y(T##_raw{r.y}) {}',
                'T2(const T2##_raw& r) : x(T##_raw{r.y}), y(T##_raw{r.x}) {}',
            ),
            (
                'fp8x2-bf16-lane-swap',
                fp8_h,
                'return {__nv_cvt_fp8_to_bf16raw(x, kind).x, __nv_cvt_fp8_to_bf16raw(x >> 8, kind).x};',
                'return {__nv_cvt_fp8_to_bf16raw(x >> 8, kind).x, __nv_cvt_fp8_to_bf16raw(x, kind).x};',
            ),
        ]
        for label, header_path, target, repl in controls:
            orig = header_path.read_text()
            mut = orig.replace(target, repl, 1)
            if mut == orig:
                raise SystemExit(f'failed to inject control {label}')
            header_path.write_text(mut)
            try:
                run([cmake, '--build', str(cbld), '--target', 'bf16x2_const_default'], env=env)
                bad = run([str(cbld / 'bf16x2_const_default')], env=env).stdout
                try:
                    verify_output(bad, golden)
                except ValueError:
                    pass
                else:
                    raise SystemExit(f'control {label} was not rejected')
            finally:
                header_path.write_text(orig)

    print(f"relocated BF16x2 const consumer: {golden['line_count']} CUDA 13.5.1 host lines exact (default + vectors), 3 wrong-lane controls rejected")


if __name__ == '__main__':
    main()
