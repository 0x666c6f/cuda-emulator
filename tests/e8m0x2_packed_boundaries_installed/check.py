# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-consumer check for packed cuda_fp8.h (e8m0x2) lane order, rounding, saturation, and special encodings."""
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


def midpoint_control(reference, label):
    # One row per saturation and rounding combination. Each row emits
    # double, float and BF16 words, first with NaN low and then NaN high.
    row_size = 12
    if label == 'narrow-lane-swap':
        expected = bytearray(reference)
        for offset in range(2, len(expected), 6):
            expected[offset:offset + 2] = expected[offset:offset + 2][::-1]
        return bytes(expected)
    if label == 'wrong-round-mode':
        rows = [reference[i:i + row_size] for i in range(0, len(reference), row_size)]
        for base in (0, 4):
            rows[base + 1], rows[base + 2] = rows[base + 2], rows[base + 1]
        return b''.join(rows)
    if label == 'wrong-saturation-mode':
        saturated = reference[4 * row_size:]
        return saturated + saturated
    return reference  # Widening control does not affect this narrowing probe.


def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)

    golden = json.loads((HERE / 'golden.json').read_text())
    midpoint = bytes.fromhex((HERE / 'top-midpoint-gb10.hex').read_text())
    if len(midpoint) != 96:
        raise SystemExit('expected 48 packed E8M0 midpoint reference words')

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
        shutil.copy(HERE / 'top-midpoint.cu', csrc / 'top-midpoint.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(e8m0x2_packed_boundaries_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(e8m0x2_packed_boundaries_consumer boundaries.cpp)\n'
            'target_link_libraries(e8m0x2_packed_boundaries_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(e8m0x2_packed_boundaries_consumer PRIVATE -Wall -Wextra -Werror)\n'
            'add_executable(e8m0x2_top_midpoint_consumer top-midpoint.cpp)\n'
            'target_link_libraries(e8m0x2_top_midpoint_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(e8m0x2_top_midpoint_consumer PRIVATE -Wall -Wextra -Werror)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        out = run([str(cbld / 'e8m0x2_packed_boundaries_consumer')], env=env).stdout
        verify_output(out, golden)
        midpoint_cmd = [str(cbld / 'e8m0x2_top_midpoint_consumer')]
        if run(midpoint_cmd, env=env).stdout != midpoint:
            raise SystemExit('packed E8M0 midpoint bytes differ from GB10')

        # Negative controls on the disposable relocated installation.
        orig = fp8_h.read_text()
        controls = [
            (
                'narrow-lane-swap',
                'return __nv_cvt_float_to_e8m0(x.x, sat, mode) |\n'
                '         (__nv_cvt_float_to_e8m0(x.y, sat, mode) << 8);',
                'return __nv_cvt_float_to_e8m0(x.y, sat, mode) |\n'
                '         (__nv_cvt_float_to_e8m0(x.x, sat, mode) << 8);',
            ),
            (
                'widen-lane-swap',
                'return {__nv_cvt_e8m0_to_bf16raw(x).x, __nv_cvt_e8m0_to_bf16raw(x >> 8).x};',
                'return {__nv_cvt_e8m0_to_bf16raw(x >> 8).x, __nv_cvt_e8m0_to_bf16raw(x).x};',
            ),
            (
                'wrong-round-mode',
                'const bool up = mode == cudaRoundPosInf, nearest = mode == cudaRoundNearest;',
                'const bool up = mode == cudaRoundZero, nearest = mode == cudaRoundNearest;',
            ),
            (
                'wrong-saturation-mode',
                'const unsigned top = sat == __NV_NOSAT ? 255 : 254;',
                'const unsigned top = 254;',
            ),
        ]
        for label, target, repl in controls:
            mut = orig.replace(target, repl, 1)
            if mut == orig:
                raise SystemExit(f'failed to inject control {label}')
            fp8_h.write_text(mut)
            try:
                run([cmake, '--build', str(cbld), '--parallel'], env=env)
                bad = run([str(cbld / 'e8m0x2_packed_boundaries_consumer')], env=env).stdout
                actual = run(midpoint_cmd, env=env).stdout
                expected = midpoint_control(midpoint, label)
                if actual != expected or (label != 'widen-lane-swap' and actual == midpoint):
                    raise SystemExit(f'control {label} did not produce the expected midpoint words')
                try:
                    verify_output(bad, golden)
                except ValueError:
                    pass
                else:
                    raise SystemExit(f'control {label} was not rejected')
            finally:
                fp8_h.write_text(orig)

    print(f"relocated packed E8M0x2 boundaries: {golden['line_count']} CUDA 13.5 lines and 96 GB10 midpoint bytes exact, 4 controls rejected")


if __name__ == '__main__':
    main()
