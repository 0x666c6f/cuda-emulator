# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-consumer check for packed cuda_fp8.h (e4m3x2) lane-order, rounding, and saturation boundaries."""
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
    if label == 'lost-zero-sign':
        return bytes(byte & 0x7f for byte in reference)
    if label == 'wrong-round-mode':
        return bytes(byte & 0xfe for byte in reference)
    expected = bytearray(reference)
    for offset in range(2, len(expected), 8):  # float2 only
        expected[offset:offset + 2] = expected[offset:offset + 2][::-1]
    return bytes(expected)


def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)

    golden = json.loads((HERE / 'golden.json').read_text())

    zero_tie = bytes.fromhex((HERE / 'zero-tie-gb10.hex').read_text())
    if len(zero_tie) != 128:
        raise SystemExit('expected 64 packed E4M3 signed-zero tie reference words')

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
        shutil.copy(HERE / 'zero-tie.cu', csrc / 'zero-tie.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(e4m3x2_packed_boundaries_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(e4m3x2_packed_boundaries_consumer boundaries.cpp)\n'
            'target_link_libraries(e4m3x2_packed_boundaries_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(e4m3x2_packed_boundaries_consumer PRIVATE -Wall -Wextra -Werror)\n'
            'add_executable(e4m3x2_zero_tie_consumer zero-tie.cpp)\n'
            'target_link_libraries(e4m3x2_zero_tie_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(e4m3x2_zero_tie_consumer PRIVATE -Wall -Wextra -Werror)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        out = run([str(cbld / 'e4m3x2_packed_boundaries_consumer')], env=env).stdout
        verify_output(out, golden)

        zero_tie_cmd = [str(cbld / 'e4m3x2_zero_tie_consumer')]
        if run(zero_tie_cmd, env=env).stdout != zero_tie:
            raise SystemExit('packed E4M3 signed-zero tie words differ from GB10')

        # Negative controls on the disposable relocated installation.
        orig = fp8_h.read_text()
        controls = [
            (
                'narrow-lane-swap',
                'return __nv_cvt_float_to_fp8(x.x, sat, kind) |\n'
                '         (__nv_cvt_float_to_fp8(x.y, sat, kind) << 8);',
                'return __nv_cvt_float_to_fp8(x.y, sat, kind) |\n'
                '         (__nv_cvt_float_to_fp8(x.x, sat, kind) << 8);',
            ),
            (
                'widen-lane-swap',
                'return {__nv_cvt_fp8_to_halfraw(x, kind).x, __nv_cvt_fp8_to_halfraw(x >> 8, kind).x};',
                'return {__nv_cvt_fp8_to_halfraw(x >> 8, kind).x, __nv_cvt_fp8_to_halfraw(x, kind).x};',
            ),
            (
                'wrong-saturation-mode',
                'if (code > limit) code = sat == __NV_NOSAT ? limit + 1 : limit;',
                'if (code > limit) code = limit;',
            ),
            (
                'wrong-round-mode',
                'unsigned code = narrow<E, M>(mag, e5 ? Format{5, 2} : Format{4, 3}, cudaRoundNearest);',
                'unsigned code = narrow<E, M>(mag, e5 ? Format{5, 2} : Format{4, 3}, cudaRoundZero);',
            ),
            (
                'lost-zero-sign',
                'return sign | code;',
                'return mag ? sign | code : code;',
            ),
        ]
        for label, target, repl in controls:
            mut = orig.replace(target, repl, 1)
            if mut == orig:
                raise SystemExit(f'failed to inject control {label}')
            fp8_h.write_text(mut)
            try:
                run([cmake, '--build', str(cbld), '--parallel'], env=env)
                bad = run([str(cbld / 'e4m3x2_packed_boundaries_consumer')], env=env).stdout
                if label in ('narrow-lane-swap', 'wrong-round-mode', 'lost-zero-sign'):
                    actual = run(zero_tie_cmd, env=env).stdout
                    if actual == zero_tie or actual != zero_tie_control(zero_tie, label):
                        raise SystemExit(f'control {label} did not change the expected E4M3 words')
                try:
                    verify_output(bad, golden)
                except ValueError:
                    pass
                else:
                    raise SystemExit(f'control {label} was not rejected')
            finally:
                fp8_h.write_text(orig)

    print(f"relocated packed E4M3x2 boundaries: {golden['line_count']} CUDA 13.5.1 host lines and 64 GB10 signed-zero tie words exact, 5 controls rejected")


if __name__ == '__main__':
    main()
