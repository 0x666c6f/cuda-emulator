# SPDX-License-Identifier: Apache-2.0
"""Replay E3M2 FP32 midpoint overflow against the relocated installation."""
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
        header = (relocated / include_path / 'include/cuda_fp6.h').resolve()
        if relocated.resolve() not in header.parents:
            raise SystemExit('cuda_fp6.h resolved outside the relocated installation')

        consumer = root / 'consumer'
        consumer.mkdir()
        shutil.copyfile(HERE / 'nan-midpoint.cu', consumer / 'nan-midpoint.cpp')
        shutil.copyfile(HERE / 'consumer.cmake', consumer / 'CMakeLists.txt')
        compiled = root / 'build'
        subprocess.run([cmake, '-S', str(consumer), '-B', str(compiled),
                        f'-DCMAKE_CXX_COMPILER={cxx}',
                        f'-DCMAKE_PREFIX_PATH={relocated}',
                        f'-DCMAKE_BUILD_TYPE={config or "Release"}'], check=True, env=env)

        def replay():
            subprocess.run([cmake, '--build', str(compiled), '--parallel'], check=True, env=env)
            return subprocess.check_output([str(compiled / 'nan-midpoint')], env=env)

        golden = (HERE / 'golden.hex').read_bytes()
        if replay() != golden:
            raise SystemExit('E3M2 NaN/midpoint words differ from CUDA host and GB10')
        orig = header.read_text()
        target = (
            'const unsigned lo = __nv_cvt_float_to_fp6(x.x, kind, mode);\n'
            '  return lo | (__nv_cvt_float_to_fp6(x.y, kind, mode) << 8);'
        )
        swapped = (
            'const unsigned lo = __nv_cvt_float_to_fp6(x.y, kind, mode);\n'
            '  return lo | (__nv_cvt_float_to_fp6(x.x, kind, mode) << 8);'
        )
        if orig.count(target) != 1:
            raise SystemExit('could not locate the packed FP6 float lane order')
        header.write_text(orig.replace(target, swapped))
        words = golden.splitlines(keepends=True)
        wrong = b''.join(words[i ^ 1] for i in range(len(words)))
        if replay() != wrong or wrong == golden:
            raise SystemExit('the lane-swap fault did not reverse the expected words')
    print('Eight E3M2 words match CUDA host and GB10; the lane swap exchanged each pair')



if __name__ == '__main__':
    main()
