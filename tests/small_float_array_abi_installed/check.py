# SPDX-License-Identifier: Apache-2.0
"""Verify array stride, alignment, and byte-copy preservation for merged packed FP4/FP6/FP8 types."""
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

        # 1. Build & run standalone relocated CMake consumer (default + CUDA_EMU_ENABLE_VECTORS).
        csrc = td / 'consumer'
        cbld = td / 'consumer-build'
        csrc.mkdir()
        shutil.copy(HERE / 'array_abi.cpp', csrc / 'array_abi.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(small_float_array_abi_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(array_abi_default array_abi.cpp)\n'
            'target_compile_options(array_abi_default PRIVATE -Wall -Wextra -Werror)\n'
            'target_link_libraries(array_abi_default PRIVATE cuda_emulator::cuda_emulator)\n'
            'add_executable(array_abi_vectors array_abi.cpp)\n'
            'target_compile_definitions(array_abi_vectors PRIVATE CUDA_EMU_ENABLE_VECTORS)\n'
            'target_compile_options(array_abi_vectors PRIVATE -Wall -Wextra -Werror)\n'
            'target_link_libraries(array_abi_vectors PRIVATE cuda_emulator::cuda_emulator)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        for target in ('array_abi_default', 'array_abi_vectors'):
            out = run([str(cbld / target)], env=env).stdout
            digest = sha256(out).hexdigest()
            if digest != golden:
                raise SystemExit(f'{target} output mismatch: got {digest}, expected {golden}')

        # 2. Negative controls on the disposable relocated installation.
        # 2a. Wrong-stride / alignment control: alignas(4) -> alignas(8) on __nv_fp6x4_e3m2 in cuda_fp6.h.
        orig_fp6 = fp6_h.read_text()
        mut_stride = orig_fp6.replace('struct alignas(4) __nv_fp6x4_e3m2', 'struct alignas(8) __nv_fp6x4_e3m2', 1)
        if mut_stride == orig_fp6:
            raise SystemExit('failed to inject wrong-stride control')
        fp6_h.write_text(mut_stride)
        try:
            run([cxx, '-std=c++17', '-fsyntax-only', '-I', str(headers), '-I', str(headers / 'include'),
                 str(HERE / 'array_abi.cpp')], expect_ok=False, env=env)
        finally:
            fp6_h.write_text(orig_fp6)

        # 2b. Lane-mutation control: swap f.x <-> f.y in __nv_fp8x4_e4m3(float4) in cuda_fp8.h.
        orig_fp8 = fp8_h.read_text()
        idx8 = orig_fp8.index('struct alignas(4) __nv_fp8x4_e4m3')
        mut_lane = orig_fp8[:idx8] + orig_fp8[idx8:].replace('float2{f.x, f.y}', 'float2{f.y, f.x}', 1)
        if mut_lane == orig_fp8:
            raise SystemExit('failed to inject lane-mutation control')
        fp8_h.write_text(mut_lane)
        try:
            run([cmake, '--build', str(cbld), '--target', 'array_abi_default'], env=env)
            bad_out = run([str(cbld / 'array_abi_default')], env=env).stdout
            if sha256(bad_out).hexdigest() == golden:
                raise SystemExit('relocated array-ABI consumer accepted lane-mutation control')
        finally:
            fp8_h.write_text(orig_fp8)

    print('relocated packed array ABI consumer: 11 packed FP4/FP6/FP8 types exact (default + vectors), wrong-stride + lane controls rejected')


if __name__ == '__main__':
    main()
