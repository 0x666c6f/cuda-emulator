# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-consumer check for packed cuda_fp6.h (e2m3x2) lane-order, halfway-neighbor, and saturation boundaries."""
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


def zero_tie_control(reference, label):
    expected = bytearray(reference)
    if label == 'narrow-lane-swap':
        for offset in range(2, len(expected), 8):  # float2 only
            expected[offset:offset + 2] = expected[offset:offset + 2][::-1]
    if label == 'lost-zero-sign':
        for offset in range(0, len(expected) // 2, 2):  # negative-zero rows only
            zero_lane = (offset // 8) % 2
            expected[offset + zero_lane] &= ~0x20
    return bytes(expected)



def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)

    golden = json.loads((HERE / 'golden.json').read_text())

    zero_tie = bytes.fromhex((HERE / 'zero-tie-gb10.hex').read_text())
    if len(zero_tie) != 128:
        raise SystemExit('expected 64 packed E2M3 signed-zero tie reference words')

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
        small_float_h = headers / 'small_float.h'
        if not fp6_h.is_file() or not small_float_h.is_file():
            raise SystemExit(f'expected installed headers missing under {headers}')

        csrc = td / 'consumer'
        cbld = td / 'consumer-build'
        csrc.mkdir()
        shutil.copy(HERE / 'boundaries.cpp', csrc / 'boundaries.cpp')
        shutil.copy(HERE / 'zero-tie.cu', csrc / 'zero-tie.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(e2m3x2_packed_boundaries_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(e2m3x2_packed_boundaries_consumer boundaries.cpp)\n'
            'target_link_libraries(e2m3x2_packed_boundaries_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(e2m3x2_packed_boundaries_consumer PRIVATE -Wall -Wextra -Werror)\n'
            'add_executable(e2m3x2_zero_tie_consumer zero-tie.cpp)\n'
            'target_link_libraries(e2m3x2_zero_tie_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(e2m3x2_zero_tie_consumer PRIVATE -Wall -Wextra -Werror)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        out = run([str(cbld / 'e2m3x2_packed_boundaries_consumer')], env=env).stdout
        verify_output(out, golden)

        zero_tie_cmd = [str(cbld / 'e2m3x2_zero_tie_consumer')]
        if run(zero_tie_cmd, env=env).stdout != zero_tie:
            raise SystemExit('packed E2M3 signed-zero tie words differ from GB10')

        # Negative controls on the disposable relocated installation.
        controls = [
            (
                'narrow-lane-swap',
                fp6_h,
                'const unsigned lo = __nv_cvt_float_to_fp6(x.x, kind, mode);\n'
                '  return lo | (__nv_cvt_float_to_fp6(x.y, kind, mode) << 8);',
                'const unsigned lo = __nv_cvt_float_to_fp6(x.y, kind, mode);\n'
                '  return lo | (__nv_cvt_float_to_fp6(x.x, kind, mode) << 8);',
            ),
            (
                'widen-lane-swap',
                fp6_h,
                'return {__nv_cvt_fp6_to_halfraw(__nv_fp6_storage_t(x), kind).x, '
                '__nv_cvt_fp6_to_halfraw(__nv_fp6_storage_t(x >> 8), kind).x};',
                'return {__nv_cvt_fp6_to_halfraw(__nv_fp6_storage_t(x >> 8), kind).x, '
                '__nv_cvt_fp6_to_halfraw(__nv_fp6_storage_t(x), kind).x};',
            ),
            (
                'wrong-directed-round-mode',
                small_float_h,
                'const bool away = mode == (neg ? cudaRoundMinInf : cudaRoundPosInf);',
                'const bool away = mode == (neg ? cudaRoundPosInf : cudaRoundMinInf);',
            ),
            (
                'wrong-tie-to-even',
                small_float_h,
                '(lost == half && (code & 1))',
                '(lost == half)',
            ),
        ]
        for label, header_path, target, repl in controls:
            orig = header_path.read_text()
            mut = orig.replace(target, repl, 1)
            if mut == orig:
                raise SystemExit(f'failed to inject control {label}')
            header_path.write_text(mut)
            try:
                run([cmake, '--build', str(cbld), '--parallel'], env=env)
                bad = run([str(cbld / 'e2m3x2_packed_boundaries_consumer')], env=env).stdout
                if label == 'narrow-lane-swap':
                    actual = run(zero_tie_cmd, env=env).stdout
                    if actual == zero_tie or actual != zero_tie_control(zero_tie, label):
                        raise SystemExit('lane swap did not reverse the expected E2M3 float lanes')
                try:
                    verify_output(bad, golden)
                except ValueError:
                    pass
                else:
                    raise SystemExit(f'control {label} was not rejected')
            finally:
                header_path.write_text(orig)

        original = small_float_h.read_text()
        mutant = original.replace('if (!exp && !fraction) return sign;',
                                  'if (!exp && !fraction) return 0;', 1)
        if mutant == original:
            raise SystemExit('failed to inject lost-zero-sign control')
        small_float_h.write_text(mutant)
        try:
            run([cmake, '--build', str(cbld), '--target', 'e2m3x2_zero_tie_consumer'], env=env)
            actual = run(zero_tie_cmd, env=env).stdout
            if actual == zero_tie or actual != zero_tie_control(zero_tie, 'lost-zero-sign'):
                raise SystemExit('sign loss did not clear the expected E2M3 zero signs')
        finally:
            small_float_h.write_text(original)

    print(f"relocated packed E2M3x2 boundaries: {golden['line_count']} CUDA 13.5.1 host lines and 64 GB10 signed-zero tie words exact, 5 controls rejected")


if __name__ == '__main__':
    main()
