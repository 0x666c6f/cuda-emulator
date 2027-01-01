# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-consumer check for scalar cuda_fp8.h E8M0 rounding, saturation, and special-value boundaries."""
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
    fallback = bytes.fromhex(golden['rounding_fallback_gb10_hex'])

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

        csrc = td / 'consumer'
        cbld = td / 'consumer-build'
        csrc.mkdir()
        shutil.copy(HERE / 'boundaries.cpp', csrc / 'boundaries.cpp')
        shutil.copy(HERE / 'fallback.cu', csrc / 'fallback.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(e8m0_scalar_boundaries_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(e8m0_scalar_boundaries_consumer boundaries.cpp)\n'
            'target_link_libraries(e8m0_scalar_boundaries_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(e8m0_scalar_boundaries_consumer PRIVATE -Wall -Wextra -Werror)\n'
            'add_executable(e8m0_rounding_fallback fallback.cpp)\n'
            'target_link_libraries(e8m0_rounding_fallback PRIVATE cuda_emulator::cuda_emulator)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        def verify_boundaries():
            out = run([str(cbld / 'e8m0_scalar_boundaries_consumer')], env=env).stdout
            verify_output(out, golden)

        def verify_fallback():
            out = run([str(cbld / 'e8m0_rounding_fallback')], env=env).stdout
            if out != fallback:
                raise ValueError(f'rounding fallback differs from GB10: {out.hex()}')

        verify_boundaries()
        verify_fallback()

        # Negative controls on the disposable relocated installation.
        orig = fp8_h.read_text()
        controls = [
            (
                'wrong-round-mode',
                'const bool up = mode == cudaRoundPosInf, nearest = mode == cudaRoundNearest;',
                'const bool up = mode == cudaRoundZero, nearest = mode == cudaRoundNearest;',
                verify_boundaries,
            ),
            (
                'wrong-saturation-mode',
                'const unsigned top = sat == __NV_NOSAT ? 255 : 254;',
                'const unsigned top = 254;',
                verify_boundaries,
            ),
            (
                'wrong-subnormal-widening',
                'return {uint16_t(x == 255 ? 0x7fff : x == 0 ? 0x0040 : x << 7)};',
                'return {uint16_t(x == 255 ? 0x7fff : x == 0 ? 0x0000 : x << 7)};',
                verify_boundaries,
            ),
            (
                'wrong-rounding-fallback',
                '    mode = cudaRoundPosInf;',
                '    mode = cudaRoundZero;',
                verify_fallback,
            ),
        ]
        for label, target, repl, verify in controls:
            if orig.count(target) != 1:
                raise SystemExit(f'cannot uniquely inject control {label}')
            mut = orig.replace(target, repl, 1)
            fp8_h.write_text(mut)
            try:
                run([cmake, '--build', str(cbld), '--parallel'], env=env)
                try:
                    verify()
                except ValueError:
                    pass
                else:
                    raise SystemExit(f'control {label} was not rejected')
            finally:
                fp8_h.write_text(orig)

    print(f"relocated E8M0: {golden['line_count']} CUDA 13.5 boundary lines and "
          f"{len(fallback)} GB10 rounding-fallback bytes exact, {len(controls)} controls rejected")


if __name__ == '__main__':
    main()
