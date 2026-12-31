# SPDX-License-Identifier: Apache-2.0
"""Relocated two-TU installed-consumer check for packed BF16x2 (__nv_bfloat162 / __nv_bfloat162_raw) transfer."""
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
        bf16_h = headers / 'include' / 'cuda_bf16.h'
        if not bf16_h.is_file():
            raise SystemExit(f'cuda_bf16.h missing from relocated installation: {bf16_h}')

        csrc = td / 'consumer'
        cbld = td / 'consumer-build'
        csrc.mkdir()
        shutil.copy(HERE / 'tu_pack.cpp', csrc / 'tu_pack.cpp')
        shutil.copy(HERE / 'tu_unpack.cpp', csrc / 'tu_unpack.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(bf16x2_cross_tu_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(bf16x2_cross_tu_default tu_pack.cpp tu_unpack.cpp)\n'
            'target_link_libraries(bf16x2_cross_tu_default PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(bf16x2_cross_tu_default PRIVATE -Wall -Wextra -Werror)\n'
            'add_executable(bf16x2_cross_tu_vectors tu_pack.cpp tu_unpack.cpp)\n'
            'target_link_libraries(bf16x2_cross_tu_vectors PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_definitions(bf16x2_cross_tu_vectors PRIVATE CUDA_EMU_ENABLE_VECTORS)\n'
            'target_compile_options(bf16x2_cross_tu_vectors PRIVATE -Wall -Wextra -Werror)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        for target in ('bf16x2_cross_tu_default', 'bf16x2_cross_tu_vectors'):
            out = run([str(cbld / target)], env=env).stdout
            verify_output(out, golden)

        # Negative lane-swap controls on the disposable relocated installation.
        orig = bf16_h.read_text()
        controls = [
            (
                'halves-lane-swap',
                'CUDA_EMU_FN(__nv_bfloat162, __halves2bfloat162, (__nv_bfloat16 a, __nv_bfloat16 b), (__nv_bfloat162{a, b}))',
                'CUDA_EMU_FN(__nv_bfloat162, __halves2bfloat162, (__nv_bfloat16 a, __nv_bfloat16 b), (__nv_bfloat162{b, a}))',
            ),
            (
                'floats-lane-swap',
                'CUDA_EMU_FN(__nv_bfloat162, __floats2bfloat162_rn, (float x, float y), (__nv_bfloat162{__float2bfloat16_rn(x), __float2bfloat16_rn(y)}))',
                'CUDA_EMU_FN(__nv_bfloat162, __floats2bfloat162_rn, (float x, float y), (__nv_bfloat162{__float2bfloat16_rn(y), __float2bfloat16_rn(x)}))',
            ),
            (
                'widen-lane-swap',
                'CUDA_EMU_FN(float2, __bfloat1622float2, (__nv_bfloat162 a), make_float2(wide(a.x), wide(a.y)))',
                'CUDA_EMU_FN(float2, __bfloat1622float2, (__nv_bfloat162 a), make_float2(wide(a.y), wide(a.x)))',
            ),
        ]
        for label, target, repl in controls:
            mut = orig.replace(target, repl, 1)
            if mut == orig:
                raise SystemExit(f'failed to inject control {label}')
            bf16_h.write_text(mut)
            try:
                run([cmake, '--build', str(cbld), '--target', 'bf16x2_cross_tu_default'], env=env)
                bad = run([str(cbld / 'bf16x2_cross_tu_default')], env=env).stdout
                try:
                    verify_output(bad, golden)
                except ValueError:
                    pass
                else:
                    raise SystemExit(f'control {label} was not rejected')
            finally:
                bf16_h.write_text(orig)

    print(f"relocated cross-TU BF16x2: {golden['line_count']} CUDA 13.5.1 host lines exact (default + vectors), 3 lane-swap controls rejected")


if __name__ == '__main__':
    main()
