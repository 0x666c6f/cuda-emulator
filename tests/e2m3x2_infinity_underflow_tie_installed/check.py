# SPDX-License-Identifier: Apache-2.0
"""Replay E2M3 FP32 midpoint overflow against the relocated installation."""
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
            raise SystemExit('E2M3 infinity/underflow words differ from CUDA host and GB10')
        orig = header.read_text()
        target = 'if (exp == max_exp) return fraction ? cap : sign | cap;'
        if orig.count(target) != 1:
            raise SystemExit('could not locate the infinity clamp')
        header.write_text(orig.replace(
            target, 'if (exp == max_exp) return fraction ? cap : sign | (cap - 1);'
        ))
        wrong = b'3e00\n003e\n' * 2 + b'3e01\n013e\n' + b'3e00\n003e\n'
        if replay() != wrong or wrong == golden:
            raise SystemExit('lowering the infinity clamp did not change exactly the infinity lanes')
    print('Eight E2M3 words match CUDA host and GB10; the clamp fault changed only infinity lanes')



if __name__ == '__main__':
    main()
