# SPDX-License-Identifier: Apache-2.0
"""Relocated two-TU installed-consumer check for packed FP16x2 (__half2) transfer."""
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
        half_h = headers / 'half.h'
        if not half_h.is_file():
            raise SystemExit(f'half.h missing from relocated installation: {half_h}')

        csrc = td / 'consumer'
        cbld = td / 'consumer-build'
        csrc.mkdir()
        shutil.copy(HERE / 'tu_pack.cpp', csrc / 'tu_pack.cpp')
        shutil.copy(HERE / 'tu_unpack.cpp', csrc / 'tu_unpack.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(fp16x2_cross_tu_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(fp16x2_cross_tu_default tu_pack.cpp tu_unpack.cpp)\n'
            'target_link_libraries(fp16x2_cross_tu_default PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(fp16x2_cross_tu_default PRIVATE -Wall -Wextra -Werror)\n'
            'add_executable(fp16x2_cross_tu_vectors tu_pack.cpp tu_unpack.cpp)\n'
            'target_link_libraries(fp16x2_cross_tu_vectors PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_definitions(fp16x2_cross_tu_vectors PRIVATE CUDA_EMU_ENABLE_VECTORS)\n'
            'target_compile_options(fp16x2_cross_tu_vectors PRIVATE -Wall -Wextra -Werror)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        for target in ('fp16x2_cross_tu_default', 'fp16x2_cross_tu_vectors'):
            out = run([str(cbld / target)], env=env).stdout
            verify_output(out, golden)

        # Negative lane-swap controls on the disposable relocated installation.
        orig = half_h.read_text()
        controls = [
            (
                'halves-lane-swap',
                'CUDA_EMU_FN(half2, __halves2half2, (half a, half b), (half2{a, b}))',
                'CUDA_EMU_FN(half2, __halves2half2, (half a, half b), (half2{b, a}))',
            ),
            (
                'floats-lane-swap',
                'CUDA_EMU_FN(half2, __floats2half2_rn, (float x, float y), (half2{__float2half_rn(x), __float2half_rn(y)}))',
                'CUDA_EMU_FN(half2, __floats2half2_rn, (float x, float y), (half2{__float2half_rn(y), __float2half_rn(x)}))',
            ),
            (
                'widen-lane-swap',
                'CUDA_EMU_FN(float2, __half22float2, (half2 a), make_float2(__half2float(a.x), __half2float(a.y)))',
                'CUDA_EMU_FN(float2, __half22float2, (half2 a), make_float2(__half2float(a.y), __half2float(a.x)))',
            ),
        ]
        for label, target, repl in controls:
            mut = orig.replace(target, repl, 1)
            if mut == orig:
                raise SystemExit(f'failed to inject control {label}')
            half_h.write_text(mut)
            try:
                run([cmake, '--build', str(cbld), '--target', 'fp16x2_cross_tu_default'], env=env)
                bad = run([str(cbld / 'fp16x2_cross_tu_default')], env=env).stdout
                try:
                    verify_output(bad, golden)
                except ValueError:
                    pass
                else:
                    raise SystemExit(f'control {label} was not rejected')
            finally:
                half_h.write_text(orig)

    print(f"relocated cross-TU FP16x2: {golden['line_count']} CUDA 13.5.1 host lines exact (default + vectors), 3 lane-swap controls rejected")


if __name__ == '__main__':
    main()
