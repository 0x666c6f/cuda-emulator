# SPDX-License-Identifier: Apache-2.0
"""Verify mixed FP4, FP6, and FP8 installed header include orders from a relocated installation."""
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

    golden = json.loads((HERE / 'golden.json').read_text())['modes']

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
        fp4_h = headers / 'include' / 'cuda_fp4.h'
        fp6_h = headers / 'include' / 'cuda_fp6.h'
        fp8_h = headers / 'include' / 'cuda_fp8.h'
        for h in (fp4_h, fp6_h, fp8_h):
            if not h.is_file():
                raise SystemExit(f'missing installed header: {h}')

        # 1. Verify mixed-order compile parity with CUDA_EMU_ENABLE_VECTORS.
        for mode in (3, 4):
            run([cxx, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-fsyntax-only',
                 '-DCUDA_EMU_ENABLE_VECTORS', f'-DORDER_MODE={mode}',
                 '-I', str(headers), '-I', str(headers / 'include'),
                 str(HERE / 'composition.cpp')], env=env)

        # 2. Build & run standalone relocated CMake consumer for all 5 include modes.
        csrc = td / 'consumer'
        cbld = td / 'consumer-build'
        csrc.mkdir()
        shutil.copy(HERE / 'composition.cpp', csrc / 'composition.cpp')
        cmake_lines = [
            'cmake_minimum_required(VERSION 3.16)',
            'project(small_float_composition_relocated LANGUAGES CXX)',
            'set(CMAKE_CXX_STANDARD 17)',
            'find_package(cuda_emulator CONFIG REQUIRED)',
        ]
        for mode in range(5):
            cmake_lines += [
                f'add_executable(comp_m{mode} composition.cpp)',
                f'target_compile_definitions(comp_m{mode} PRIVATE ORDER_MODE={mode})',
                f'target_compile_options(comp_m{mode} PRIVATE -Wall -Wextra -Werror)',
                f'target_link_libraries(comp_m{mode} PRIVATE cuda_emulator::cuda_emulator)',
            ]
        (csrc / 'CMakeLists.txt').write_text('\n'.join(cmake_lines) + '\n')
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        outputs = {}
        for mode in range(5):
            out = run([str(cbld / f'comp_m{mode}')], env=env).stdout
            digest = sha256(out).hexdigest()
            if digest != golden[str(mode)]:
                raise SystemExit(f'mode {mode} output mismatch: got {digest}, expected {golden[str(mode)]}')
            outputs[mode] = out
        if outputs[0] + outputs[1] + outputs[2] != outputs[3] or outputs[3] != outputs[4]:
            raise SystemExit('mixed-order outputs differ from individual header concatenation')

        # 3. Negative controls on the disposable relocated installation.
        # 3a. Definition/layout fault: alter alignas(4) -> alignas(8) on __nv_fp6x4_e3m2 in cuda_fp6.h.
        orig_fp6 = fp6_h.read_text()
        mut_def = orig_fp6.replace('struct alignas(4) __nv_fp6x4_e3m2', 'struct alignas(8) __nv_fp6x4_e3m2', 1)
        if mut_def == orig_fp6:
            raise SystemExit('failed to inject definition/layout fault')
        fp6_h.write_text(mut_def)
        try:
            run([cxx, '-std=c++17', '-fsyntax-only', '-DORDER_MODE=3',
                 '-I', str(headers), '-I', str(headers / 'include'),
                 str(HERE / 'composition.cpp')], expect_ok=False, env=env)
        finally:
            fp6_h.write_text(orig_fp6)

        # 3b. Lane-layout fault: swap f.x <-> f.y in __nv_fp4x4_e2m1(float4) in cuda_fp4.h.
        orig_fp4 = fp4_h.read_text()
        idx4 = orig_fp4.index('struct alignas(2) __nv_fp4x4_e2m1')
        mut_lane = orig_fp4[:idx4] + orig_fp4[idx4:].replace('float2{f.x, f.y}', 'float2{f.y, f.x}', 1)
        if mut_lane == orig_fp4:
            raise SystemExit('failed to inject lane-layout fault')
        fp4_h.write_text(mut_lane)
        try:
            run([cmake, '--build', str(cbld), '--target', 'comp_m4'], env=env)
            bad_out = run([str(cbld / 'comp_m4')], env=env).stdout
            if sha256(bad_out).hexdigest() == golden['4']:
                raise SystemExit('relocated mixed-order consumer accepted lane-layout mutation')
        finally:
            fp4_h.write_text(orig_fp4)

    print('relocated FP4/FP6/FP8 header composition: 5 include modes (individual + both mixed orders) match CUDA 13.5.79, 2 faults rejected')


if __name__ == '__main__':
    main()
