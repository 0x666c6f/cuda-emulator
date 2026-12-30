# SPDX-License-Identifier: Apache-2.0
"""Standalone relocated-consumer behavioral replay for packed __nv_fp8x2_e8m0 against its retained GB10 golden."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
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


def check_packed2_replay(data, golden):
    if len(data) != 65536 * 8 + 65536 * 20:
        raise ValueError('wrong packed2 FP8 E8M0 capture length')
    if sha256(data).hexdigest() != golden['output_sha256']:
        raise ValueError('packed2 FP8 E8M0 output differs from GB10')


def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)

    golden = json.loads((TESTS / 'fp8x2_e8m0_packed/gb10.json').read_text())
    inputs = run([sys.executable, '-IB', str(TESTS / 'small_float/narrow.py'), '--generate'], env=env).stdout
    if sha256(inputs).hexdigest() != golden['input_sha256']:
        raise SystemExit('narrow.py input hash mismatch against fp8x2_e8m0_packed')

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
        shutil.copy(TESTS / 'fp8x2_e8m0_packed/packed.cu', csrc / 'packed.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(fp8x2_e8m0_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(fp8x2_e8m0_consumer packed.cpp)\n'
            'target_link_libraries(fp8x2_e8m0_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        packed_out = run([str(cbld / 'fp8x2_e8m0_consumer')], input_bytes=inputs, env=env).stdout
        check_packed2_replay(packed_out, golden)

        # 2. End-to-end injected lane-swap controls on the disposable relocated installation.
        orig_h = fp8_h.read_text()
        idx = orig_h.index('struct alignas(2) __nv_fp8x2_e8m0')

        # 2a. Constructor lane swap: swap x.x <-> x.y in __nv_fp8x2_e8m0(__half2 x)
        mut_ctor = orig_h[:idx] + orig_h[idx:].replace(
            'float2{__half2float(x.x), __half2float(x.y)}',
            'float2{__half2float(x.y), __half2float(x.x)}',
            1,
        )
        if mut_ctor == orig_h:
            raise SystemExit('failed to inject packed E8M0x2 constructor lane-swap control')
        fp8_h.write_text(mut_ctor)
        try:
            run([cmake, '--build', str(cbld), '--target', 'fp8x2_e8m0_consumer'], env=env)
            bad_out = run([str(cbld / 'fp8x2_e8m0_consumer')], input_bytes=inputs, env=env).stdout
            try:
                check_packed2_replay(bad_out, golden)
            except ValueError:
                pass
            else:
                raise SystemExit('relocated consumer accepted constructor lane-swap E8M0x2 mutation')
        finally:
            fp8_h.write_text(orig_h)

        # 2b. Widening lane swap: swap b.x <-> b.y in __nv_fp8x2_e8m0::operator float2() const
        mut_widen = orig_h[:idx] + orig_h[idx:].replace(
            'float2{__bfloat162float(b.x), __bfloat162float(b.y)}',
            'float2{__bfloat162float(b.y), __bfloat162float(b.x)}',
            1,
        )
        if mut_widen == orig_h:
            raise SystemExit('failed to inject packed E8M0x2 widening lane-swap control')
        fp8_h.write_text(mut_widen)
        try:
            run([cmake, '--build', str(cbld), '--target', 'fp8x2_e8m0_consumer'], env=env)
            bad_out = run([str(cbld / 'fp8x2_e8m0_consumer')], input_bytes=inputs, env=env).stdout
            try:
                check_packed2_replay(bad_out, golden)
            except ValueError:
                pass
            else:
                raise SystemExit('relocated consumer accepted widening lane-swap E8M0x2 mutation')
        finally:
            fp8_h.write_text(orig_h)

    print('relocated packed __nv_fp8x2_e8m0 consumer: 1835008 GB10 bytes exact, 2 lane-swap controls rejected')


if __name__ == '__main__':
    main()
