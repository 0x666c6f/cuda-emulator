# SPDX-License-Identifier: Apache-2.0
"""Replay E2M1 positive zero paired with the exact negative 1.25 midpoint against the relocated installation."""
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
            raise SystemExit('E2M1 positive-zero and negative midpoint bytes differ from CUDA host and GB10')
        source = consumer / 'underflow.cpp'
        original = source.read_text()
        directed = 'cudaRoundPosInf, cudaRoundMinInf'
        if original.count(directed) != 1:
            raise SystemExit('could not locate the directed rounding modes')
        source.write_text(original.replace(directed, 'cudaRoundMinInf, cudaRoundPosInf'))
        rows = golden.splitlines(keepends=True)
        reversed_directions = b''.join(rows[:4] + rows[6:8] + rows[4:6])
        measured = replay()
        if measured != reversed_directions or measured == golden:
            raise SystemExit('reversing directed rounding did not exchange just the directed bytes')
        # The zero nibble stays fixed while the rounding nibble changes in both orders.
        for index, (before, after) in enumerate(zip(golden.splitlines(), measured.splitlines())):
            expected_delta = (0x10 if index % 2 == 0 else 0x01) if index >= 4 else 0
            if int(before, 16) ^ int(after, 16) != expected_delta:
                raise SystemExit('wrong rounding changed a lane other than the positive one')

    print('Eight E2M1 bytes match CUDA host and GB10; the directed-rounding control changed only the finite lane')


if __name__ == '__main__':
    main()
