# SPDX-License-Identifier: Apache-2.0
"""Verify cross-TU exchange of all 11 merged packed FP4/FP6/FP8 types from a relocated installation."""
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
        shutil.copy(HERE / 'tu_pack.cpp', csrc / 'tu_pack.cpp')
        shutil.copy(HERE / 'tu_unpack.cpp', csrc / 'tu_unpack.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(small_float_cross_tu_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(cross_tu_default tu_pack.cpp tu_unpack.cpp)\n'
            'target_compile_options(cross_tu_default PRIVATE -Wall -Wextra -Werror)\n'
            'target_link_libraries(cross_tu_default PRIVATE cuda_emulator::cuda_emulator)\n'
            'add_executable(cross_tu_vectors tu_pack.cpp tu_unpack.cpp)\n'
            'target_compile_definitions(cross_tu_vectors PRIVATE CUDA_EMU_ENABLE_VECTORS)\n'
            'target_compile_options(cross_tu_vectors PRIVATE -Wall -Wextra -Werror)\n'
            'target_link_libraries(cross_tu_vectors PRIVATE cuda_emulator::cuda_emulator)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        for target in ('cross_tu_default', 'cross_tu_vectors'):
            out = run([str(cbld / target)], env=env).stdout
            digest = sha256(out).hexdigest()
            if digest != golden:
                raise SystemExit(f'{target} output mismatch: got {digest}, expected {golden}')

        # 2. End-to-end lane-swap negative controls on the disposable relocated installation.
        # 2a. Constructor lane swap in tu_pack (cuda_fp6.h): f.x <-> f.y in __nv_fp6x4_e3m2(float4)
        orig_fp6 = fp6_h.read_text()
        idx6 = orig_fp6.index('struct alignas(4) __nv_fp6x4_e3m2')
        mut_fp6 = orig_fp6[:idx6] + orig_fp6[idx6:].replace('float2{f.x, f.y}', 'float2{f.y, f.x}', 1)
        if mut_fp6 == orig_fp6:
            raise SystemExit('failed to inject cross-TU constructor lane-swap control')
        fp6_h.write_text(mut_fp6)
        try:
            run([cmake, '--build', str(cbld), '--target', 'cross_tu_default'], env=env)
            bad_out = run([str(cbld / 'cross_tu_default')], env=env).stdout
            if sha256(bad_out).hexdigest() == golden:
                raise SystemExit('relocated cross-TU consumer accepted constructor lane-swap mutation')
        finally:
            fp6_h.write_text(orig_fp6)

        # 2b. Widening lane swap in tu_unpack (cuda_fp8.h): lo.x <-> lo.y in __nv_fp8x4_e5m2::operator float4()
        orig_fp8 = fp8_h.read_text()
        idx8 = orig_fp8.index('struct alignas(4) __nv_fp8x4_e5m2')
        mut_fp8 = orig_fp8[:idx8] + orig_fp8[idx8:].replace(
            '__half2float(__ushort_as_half(lo.x)), __half2float(__ushort_as_half(lo.y))',
            '__half2float(__ushort_as_half(lo.y)), __half2float(__ushort_as_half(lo.x))',
            1,
        )
        if mut_fp8 == orig_fp8:
            raise SystemExit('failed to inject cross-TU widening lane-swap control')
        fp8_h.write_text(mut_fp8)
        try:
            run([cmake, '--build', str(cbld), '--target', 'cross_tu_default'], env=env)
            bad_out = run([str(cbld / 'cross_tu_default')], env=env).stdout
            if sha256(bad_out).hexdigest() == golden:
                raise SystemExit('relocated cross-TU consumer accepted widening lane-swap mutation')
        finally:
            fp8_h.write_text(orig_fp8)

    print('relocated cross-TU small-float consumer: 11 packed FP4/FP6/FP8 types exact (default + vectors), 2 lane-swap controls rejected')


if __name__ == '__main__':
    main()
