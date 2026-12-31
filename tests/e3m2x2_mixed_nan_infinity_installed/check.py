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
            raise SystemExit('E3M2 opposite-sign quiet-NaN and infinity words differ from CUDA host and GB10')
        installed = header.read_text()
        nonfinite = 'if (exp == max_exp) return fraction ? cap : sign | cap;'
        if installed.count(nonfinite) != 1:
            raise SystemExit('could not locate the nonfinite conversion in the relocated header')

        header.write_text(installed.replace(nonfinite, 'if (exp == max_exp) return fraction ? cap - 1 : sign | cap;'))
        wrong_nan = b'1e3f\n1f1e\n1e1f\n' * 4
        if wrong_nan == golden or replay() != wrong_nan:
            raise SystemExit('changing the NaN code must change only the NaN lane')

        header.write_text(installed.replace(nonfinite, 'if (exp == max_exp) return fraction ? cap : (sign ^ f.sign()) | cap;'))
        wrong_infinity_sign = b'1f1f\n3f1f\n1f3f\n' * 4
        if wrong_infinity_sign == golden or replay() != wrong_infinity_sign:
            raise SystemExit('flipping the infinity sign must change only the infinity lane')

    print('Twelve E3M2 words match CUDA host and GB10; the NaN-code and infinity-sign controls passed')


if __name__ == '__main__':
    main()
