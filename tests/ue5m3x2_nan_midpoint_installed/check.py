# SPDX-License-Identifier: Apache-2.0
"""Replay packed UE5M3 NaN and midpoint pairs from a relocated installation."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def run(cmd, env):
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, env=env).stdout


def control_bytes(reference, label):
    words = bytearray(reference)
    for offset in range(0, len(words), 2):
        word = offset // 2
        if label == 'wrong-nan-canonicalization':
            nan_lane = (word // 4) % 2
            assert words[offset + nan_lane] == 0xff
            words[offset + nan_lane] = 0xfe
        elif word % 4 == 1:  # The swapped overload handles float2 only.
            words[offset], words[offset + 1] = words[offset + 1], words[offset]
    return bytes(words)


def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)
    reference = bytes.fromhex((HERE / 'gb10.hex').read_text())
    assert len(reference) == 256

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        stage = tmp / 'stage'
        reloc = tmp / 'relocated'
        run([cmake, '--install', build, '--prefix', '/package', '--config', config],
            dict(env, DESTDIR=str(stage)))
        shutil.move(stage / 'package', reloc)
        include = Path(includedir)
        if include.is_absolute():
            include = include.relative_to('/package')
        header = reloc / include / 'include' / 'cuda_fp8.h'
        original = header.read_text()
        shutil.copyfile(HERE / 'probe.cu', tmp / 'probe.cpp')
        (tmp / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.16)\n'
            'project(ue5m3x2_nan_midpoint LANGUAGES CXX)\n'
            'set(CMAKE_CXX_STANDARD 17)\n'
            'find_package(cuda_emulator CONFIG REQUIRED)\n'
            'add_executable(probe probe.cpp)\n'
            'target_link_libraries(probe PRIVATE cuda_emulator::cuda_emulator)\n'
            'target_compile_options(probe PRIVATE -Wall -Wextra -Werror)\n'
        )
        consumer = tmp / 'consumer'
        run([cmake, '-S', str(tmp), '-B', str(consumer),
             f'-DCMAKE_CXX_COMPILER={cxx}', f'-DCMAKE_PREFIX_PATH={reloc}',
             f'-DCMAKE_BUILD_TYPE={config}'], env)

        def replay():
            run([cmake, '--build', str(consumer)], env)
            return run([str(consumer / 'probe')], env)

        if replay() != reference:
            raise SystemExit('installed UE5M3 NaN and midpoint bytes differ from GB10')
        controls = [
            ('wrong-nan-canonicalization', 'if (mag > inf) return 255;',
             'if (mag > inf) return 254;'),
            ('narrow-lane-swap',
             'return __nv_cvt_float_to_ue5m3(x.x, sat, mode) |\n'
             '         (__nv_cvt_float_to_ue5m3(x.y, sat, mode) << 8);',
             'return __nv_cvt_float_to_ue5m3(x.y, sat, mode) |\n'
             '         (__nv_cvt_float_to_ue5m3(x.x, sat, mode) << 8);'),
        ]
        for label, target, replacement in controls:
            if original.count(target) != 1:
                raise SystemExit(f'expected one injection site for {label}')
            header.write_text(original.replace(target, replacement))
            wrong = replay()
            if wrong == reference or wrong != control_bytes(reference, label):
                raise SystemExit(f'{label} did not produce the expected byte changes')

    print('relocated packed UE5M3: 256 GB10 bytes exact, 2 controls rejected')


if __name__ == '__main__':
    main()
