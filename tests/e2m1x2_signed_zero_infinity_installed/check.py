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
            raise SystemExit('E2M1 signed-zero infinity bytes differ from CUDA host and GB10')
        source = consumer / 'neighbors.cpp'
        original = source.read_text()
        negative_zero = '0x80000000u'
        if original.count(negative_zero) != 1:
            raise SystemExit('could not locate the negative-zero input')
        source.write_text(original.replace(negative_zero, '0x00000000u'))
        words = [int(row, 16) for row in golden.splitlines()]
        zero_signs = (0x80, 0) * 4
        sign_control = ''.join(f'{word & ~mask:02x}\n' for word, mask in zip(words, zero_signs)).encode('ascii')
        if sign_control == golden or replay() != sign_control:
            raise SystemExit('substituting positive zero must clear only the negative-zero input sign')

        source.write_text(original)
        installed = header.read_text()
        nonfinite = 'if (exp == max_exp) return fraction ? cap : sign | cap;'
        if installed.count(nonfinite) != 1:
            raise SystemExit('could not locate the infinity conversion in the relocated header')
        header.write_text(installed.replace(nonfinite, 'if (exp == max_exp) return fraction ? cap : sign | (cap - 1);'))
        expected = b'86\ne0\n' * 4
        if expected == golden or replay() != expected:
            raise SystemExit('reducing the infinity clamp must change only the infinity lane')

    print('Eight E2M1 bytes match CUDA host and GB10; the independent zero-sign and infinity-clamp controls passed')


if __name__ == '__main__':
    main()
