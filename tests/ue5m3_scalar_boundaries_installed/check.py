# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-consumer check for scalar cuda_fp8.h UE5M3 rounding, saturation, and special-value boundaries."""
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
    fallback = bytes.fromhex((HERE / 'fallback-gb10.hex').read_text())
    mode_bytes = 3 * 16 * 2
    recognized_bytes = 4 * mode_bytes
    if len(fallback) != 8 * mode_bytes or fallback[recognized_bytes:] != fallback[:mode_bytes] * 4:
        raise ValueError('invalid GB10 rounding-fallback reference')
    if fallback[:mode_bytes] == fallback[mode_bytes:2 * mode_bytes]:
        raise ValueError('fixture must distinguish nearest-even from toward-zero')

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
            'project(ue5m3_scalar_boundaries_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(ue5m3_scalar_boundaries_consumer boundaries.cpp)\n'
            'target_link_libraries(ue5m3_scalar_boundaries_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(ue5m3_scalar_boundaries_consumer PRIVATE -Wall -Wextra -Werror)\n'
            'add_executable(ue5m3_rounding_fallback fallback.cpp)\n'
            'target_link_libraries(ue5m3_rounding_fallback PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(ue5m3_rounding_fallback PRIVATE -fstrict-enums)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        out = run([str(cbld / 'ue5m3_scalar_boundaries_consumer')], env=env).stdout
        verify_output(out, golden)
        fallback_cmd = [str(cbld / 'ue5m3_rounding_fallback')]
        if run(fallback_cmd, env=env).stdout != fallback:
            raise ValueError('installed UE5M3 rounding fallback differs from GB10')

        # Negative controls on the disposable relocated installation.
        orig = fp8_h.read_text()
        controls = [
            (
                'wrong-overflow-round-mode',
                'if (code == 255 && (sat != __NV_NOSAT || mode == cudaRoundZero || mode == cudaRoundMinInf))',
                'if (code == 255 && sat != __NV_NOSAT)',
            ),
            (
                'wrong-inf-saturation',
                'if (mag == inf) return sat == __NV_NOSAT ? 255 : 254;',
                'if (mag == inf) return 254;',
            ),
            (
                'wrong-halfraw-overflow-threshold',
                'return {uint16_t(x == 255 ? 0x7fff : x >= 248 ? 0x7c00 : x << 7)};',
                'return {uint16_t(x == 255 ? 0x7fff : x >= 250 ? 0x7c00 : x << 7)};',
            ),
        ]
        for label, target, repl in controls:
            mut = orig.replace(target, repl, 1)
            if mut == orig:
                raise SystemExit(f'failed to inject control {label}')
            fp8_h.write_text(mut)
            try:
                run([cmake, '--build', str(cbld), '--parallel'], env=env)
                bad = run([str(cbld / 'ue5m3_scalar_boundaries_consumer')], env=env).stdout
                try:
                    verify_output(bad, golden)
                except ValueError:
                    pass
                else:
                    raise SystemExit(f'control {label} was not rejected')
            finally:
                fp8_h.write_text(orig)

        # Rebuild with the old fallback and require a mismatch only on unrecognized modes.
        target = '    mode = cudaRoundNearest;'
        if orig.count(target) != 1:
            raise ValueError('cannot uniquely inject UE5M3 rounding-fallback fault')
        fp8_h.write_text(orig.replace(target, '    mode = cudaRoundZero;'))
        run([cmake, '--build', str(cbld), '--target', 'ue5m3_rounding_fallback'], env=env)
        bad = run(fallback_cmd, env=env).stdout
        if len(bad) != len(fallback) or bad[:recognized_bytes] != fallback[:recognized_bytes]:
            raise ValueError('fallback fault changed recognized modes or output length')
        if bad[recognized_bytes:] == fallback[recognized_bytes:]:
            raise ValueError('comparison accepted the wrong UE5M3 rounding fallback')

    print(f"relocated UE5M3: {golden['line_count']} CUDA 13.5 host boundary lines and "
          f"{len(fallback)} GB10 fallback bytes exact, 4 controls rejected")


if __name__ == '__main__':
    main()
