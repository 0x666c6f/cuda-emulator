# SPDX-License-Identifier: Apache-2.0
"""Replay E3M2 opposite-sign FP32 inputs bracketing the underflow midpoint in magnitude against the relocated installation."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def main():
    cxx, cmake, build, includedir, config = sys.argv[1:]
    env = dict(os.environ, LC_ALL='C')
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        env.pop(key, None)

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        stage = root / 'stage'
        install = [cmake, '--install', build, '--prefix', '/package']
        if config:
            install += ['--config', config]
        subprocess.run(install, check=True, capture_output=True, env=dict(env, DESTDIR=str(stage)))
        relocated = root / 'relocated'
        shutil.move(stage / 'package', relocated)
        include_path = Path(includedir)
        if include_path.is_absolute():
            include_path = include_path.relative_to('/package')
        header = (relocated / include_path / 'small_float.h').resolve()
        if relocated.resolve() not in header.parents:
            raise SystemExit('small_float.h resolved outside the relocated installation')

        consumer = root / 'consumer'
        consumer.mkdir()
        shutil.copyfile(HERE / 'underflow.cu', consumer / 'underflow.cpp')
        shutil.copyfile(HERE / 'consumer.cmake', consumer / 'CMakeLists.txt')
        compiled = root / 'build'
        subprocess.run([cmake, '-S', str(consumer), '-B', str(compiled),
                        f'-DCMAKE_CXX_COMPILER={cxx}',
                        f'-DCMAKE_PREFIX_PATH={relocated}',
                        f'-DCMAKE_BUILD_TYPE={config or "Release"}'], check=True, env=env)

        def replay():
            subprocess.run([cmake, '--build', str(compiled), '--parallel'], check=True, env=env)
            return subprocess.check_output([str(compiled / 'underflow')], env=env)

        golden = (HERE / 'golden.hex').read_bytes()
        if replay() != golden:
            raise SystemExit('E3M2 underflow bracket words differ from CUDA host and GB10')
        source = consumer / 'underflow.cpp'
        original = source.read_text()
        directed = 'cudaRoundPosInf, cudaRoundMinInf'
        if original.count(directed) != 1:
            raise SystemExit('could not locate the directed rounding modes')
        source.write_text(original.replace(directed, 'cudaRoundMinInf, cudaRoundPosInf'))
        rows = golden.splitlines(keepends=True)
        reversed_directions = b''.join(rows[:4] + rows[6:8] + rows[4:6])
        if replay() != reversed_directions or reversed_directions == golden:
            raise SystemExit('reversing directed rounding did not exchange just the directed words')

    print('Eight E3M2 words match CUDA host and GB10; the control exchanged only the directed rounding words')


if __name__ == '__main__':
    main()
