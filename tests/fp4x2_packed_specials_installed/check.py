# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-consumer check for packed cuda_fp4.h (fp4x2) lane order, signed zeros, and special encodings."""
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
        for offset in range(1, len(expected), 4):  # float2 only
            value = expected[offset]
            expected[offset] = (value >> 4) | ((value & 0x0f) << 4)
    if label == 'lost-zero-sign':
        for offset in range(len(expected) // 2):  # negative-zero rows only
            zero_sign = 0x08 if (offset // 4) % 2 == 0 else 0x80
            expected[offset] &= ~zero_sign
    return bytes(expected)


def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)

    golden = json.loads((HERE / 'golden.json').read_text())
    zero_tie = bytes.fromhex((HERE / 'zero-tie-gb10.hex').read_text())
    if len(zero_tie) != 64:
        raise SystemExit('expected 64 packed FP4 signed-zero tie reference bytes')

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
        small_float_h = headers / 'small_float.h'
        if not fp4_h.is_file() or not small_float_h.is_file():
            raise SystemExit(f'expected installed headers missing under {headers}')

        csrc = td / 'consumer'
        cbld = td / 'consumer-build'
        csrc.mkdir()
        shutil.copy(HERE / 'specials.cpp', csrc / 'specials.cpp')
        shutil.copy(HERE / 'zero-tie.cu', csrc / 'zero-tie.cpp')
        (csrc / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(fp4x2_packed_specials_relocated LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(fp4x2_packed_specials_consumer specials.cpp)\n'
            'target_link_libraries(fp4x2_packed_specials_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(fp4x2_packed_specials_consumer PRIVATE -Wall -Wextra -Werror)\n'
            'add_executable(fp4x2_zero_tie_consumer zero-tie.cpp)\n'
            'target_link_libraries(fp4x2_zero_tie_consumer PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(fp4x2_zero_tie_consumer PRIVATE -Wall -Wextra -Werror)\n'
        )
        run([cmake, '-S', str(csrc), '-B', str(cbld),
             f'-DCMAKE_CXX_COMPILER={cxx}',
             f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config or "Release"}'], env=env)
        run([cmake, '--build', str(cbld), '--parallel'], env=env)

        out = run([str(cbld / 'fp4x2_packed_specials_consumer')], env=env).stdout
        verify_output(out, golden)
        zero_tie_cmd = [str(cbld / 'fp4x2_zero_tie_consumer')]
        if run(zero_tie_cmd, env=env).stdout != zero_tie:
            raise SystemExit('packed FP4 signed-zero tie bytes differ from GB10')

        # Negative controls on the disposable relocated installation.
        controls = [
            (
                'narrow-lane-swap',
                fp4_h,
                'const unsigned lo = __nv_cvt_float_to_fp4(x.x, kind, mode);\n'
                '  return lo | (__nv_cvt_float_to_fp4(x.y, kind, mode) << 4);',
                'const unsigned lo = __nv_cvt_float_to_fp4(x.y, kind, mode);\n'
                '  return lo | (__nv_cvt_float_to_fp4(x.x, kind, mode) << 4);',
            ),
            (
                'widen-lane-swap',
                fp4_h,
                'return {__nv_cvt_fp4_to_halfraw(__nv_fp4_storage_t(x), kind).x, '
                '__nv_cvt_fp4_to_halfraw(__nv_fp4_storage_t(x >> 4), kind).x};',
                'return {__nv_cvt_fp4_to_halfraw(__nv_fp4_storage_t(x >> 4), kind).x, '
                '__nv_cvt_fp4_to_halfraw(__nv_fp4_storage_t(x), kind).x};',
            ),
            (
                'wrong-nan-representation',
                small_float_h,
                'if (exp == max_exp) return fraction ? cap : sign | cap;',
                'if (exp == max_exp) return sign | cap;',
            ),
            (
                'lost-zero-sign',
                small_float_h,
                'if (!exp && !fraction) return sign;',
                'if (!exp && !fraction) return 0;',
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
                bad = run([str(cbld / 'fp4x2_packed_specials_consumer')], env=env).stdout
                actual = run(zero_tie_cmd, env=env).stdout
                changes_zero_tie = label in ('narrow-lane-swap', 'lost-zero-sign')
                if actual != zero_tie_control(zero_tie, label) or (changes_zero_tie and actual == zero_tie):
                    raise SystemExit(f'control {label} did not produce the expected signed-zero tie bytes')
                try:
                    verify_output(bad, golden)
                except ValueError:
                    pass
                else:
                    raise SystemExit(f'control {label} was not rejected')
            finally:
                header_path.write_text(orig)

    print(f"relocated packed FP4x2 specials: {golden['line_count']} CUDA 13.5 lines and 64 GB10 signed-zero tie bytes exact, 4 controls rejected")


if __name__ == '__main__':
    main()
