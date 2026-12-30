# SPDX-License-Identifier: Apache-2.0
"""Replay E2M1 FP32 midpoint neighbors against the relocated installation."""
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
            raise SystemExit('E2M1 midpoint-neighbor words differ from CUDA host and GB10')
        orig = header.read_text()
        target = 'const bool away = mode == (neg ? cudaRoundMinInf : cudaRoundPosInf);'
        if orig.count(target) != 1:
            raise SystemExit('could not locate the packed FP4 directed rounding logic')
        header.write_text(orig.replace(
            target, 'const bool away = mode == (neg ? cudaRoundPosInf : cudaRoundMinInf);'
        ))
        words = golden.splitlines(keepends=True)
        wrong = b''.join(words[:8] + words[12:] + words[8:12])
        if replay() != wrong or wrong == golden:
            raise SystemExit('directed-rounding fault did not swap the upward and downward words')
    print('Sixteen E2M1 bytes match CUDA host and GB10; the rounding fault swapped the directed modes')



if __name__ == '__main__':
    main()
