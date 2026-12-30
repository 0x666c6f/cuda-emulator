# SPDX-License-Identifier: Apache-2.0
"""Replay FP32 neighbors of the 3.5 midpoint against the relocated installation."""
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
        shutil.copyfile(HERE / 'neighbors.cu', consumer / 'neighbors.cpp')
        shutil.copyfile(HERE / 'consumer.cmake', consumer / 'CMakeLists.txt')
        compiled = root / 'build'
        subprocess.run([cmake, '-S', str(consumer), '-B', str(compiled),
                        f'-DCMAKE_CXX_COMPILER={cxx}',
                        f'-DCMAKE_PREFIX_PATH={relocated}',
                        f'-DCMAKE_BUILD_TYPE={config or "Release"}'], check=True, env=env)

        def replay():
            subprocess.run([cmake, '--build', str(compiled), '--parallel'], check=True, env=env)
            return subprocess.check_output([str(compiled / 'neighbors')], env=env)

        golden = (HERE / 'golden.hex').read_bytes()
        if replay() != golden:
            raise SystemExit('E2M1 interior midpoint bytes differ from CUDA host and GB10')
        source = consumer / 'neighbors.cpp'
        original = source.read_text()
        nearest = 'cudaRoundNearest, cudaRoundZero'
        if original.count(nearest) != 1:
            raise SystemExit('could not locate the nearest-even rounding mode')
        source.write_text(original.replace(nearest, 'cudaRoundMinInf, cudaRoundZero'))
        rows = golden.splitlines(keepends=True)
        wrong = b''.join(rows[6:8] + rows[2:])
        if replay() != wrong or wrong == golden:
            raise SystemExit('substituting downward did not change just the nearest-even bytes')

        tie = '0x40600000u'
        if original.count(tie) != 2:
            raise SystemExit('could not locate the exact 3.5 input in both orders')
        source.write_text(original.replace(tie, '0x405fffffu'))
        neighbor = (HERE / 'neighbor.hex').read_bytes()
        if replay() != neighbor or neighbor != wrong:
            raise SystemExit('moving off the tie did not change just the positive nearest-even lane')

    print('Eight E2M1 bytes match CUDA host and GB10; downward and one-step controls isolate the positive tie lane')


if __name__ == '__main__':
    main()
