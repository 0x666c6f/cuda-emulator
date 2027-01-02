# SPDX-License-Identifier: Apache-2.0
"""Replay CUDA 13.5 FP4/FP6 raw rounding codes from a relocated installation."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def main(cxx, cmake, build, includedir, config):
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)
    reference = bytes.fromhex((HERE / 'gb10.hex').read_text())
    mode_bytes = 3 * 24 * 2
    recognized_bytes = 4 * mode_bytes
    if len(reference) != 8 * mode_bytes:
        raise ValueError('wrong GB10 capture length')
    if len({reference[i:i + mode_bytes] for i in range(0, recognized_bytes, mode_bytes)}) != 4:
        raise ValueError('the recognized rounding modes must produce distinct results')
    if reference[recognized_bytes:] != reference[:mode_bytes] * 4:
        raise ValueError('the GB10 fallback must match nearest-even')

    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        stage = work / 'stage'
        relocated = work / 'relocated'
        install = [cmake, '--install', build, '--prefix', '/package']
        if config:
            install.extend(['--config', config])
        subprocess.run(install, env=dict(env, DESTDIR=str(stage)), check=True, stdout=subprocess.DEVNULL)
        shutil.move(stage / 'package', relocated)
        include_path = Path(includedir)
        if include_path.is_absolute():
            include_path = include_path.relative_to('/package')
        headers = (relocated / include_path).resolve()
        if relocated.resolve() not in headers.parents:
            raise ValueError(f'expected relocated header directory: {headers}')

        binary = work / 'probe'
        optimize = '-O0' if config == 'Debug' else '-O3'
        command = [cxx, '-std=c++17', optimize, '-fstrict-enums', '-I', headers,
                   '-I', headers / 'include', '-x', 'c++', HERE / 'probe.cu', '-o', binary]

        def capture():
            subprocess.run(command, env=env, check=True)
            data = subprocess.check_output([binary], env=env)
            if len(data) != len(reference):
                raise ValueError('wrong emulator capture length')
            return data

        if capture() != reference:
            raise ValueError('installed FP4/FP6 raw rounding differs from GB10')

        # Fault injection is confined to this discarded installation.
        header = headers / 'small_float.h'
        text = header.read_text()
        target = 'return bits<RoundBits>(mode) > cudaRoundMinInf ? cudaRoundNearest : mode;'
        if text.count(target) != 1:
            raise ValueError('cannot inject FP4/FP6 fallback control')
        header.write_text(text.replace(target, target.replace('cudaRoundNearest', 'cudaRoundZero')))
        control = capture()
        if control[:recognized_bytes] != reference[:recognized_bytes]:
            raise ValueError('fallback mutation changed a recognized rounding mode')
        if control[recognized_bytes:] == reference[recognized_bytes:]:
            raise ValueError('comparison accepted the wrong rounding fallback')

    print('FP4/FP6 installed raw rounding: 1152 GB10 bytes exact; '
          'fallback fault rejected, all four recognized modes unaffected')


if __name__ == '__main__':
    main(*sys.argv[1:])
