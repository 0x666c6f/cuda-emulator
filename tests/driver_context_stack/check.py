# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def check_oracle(golden):
    assert golden.decode().splitlines() == [
        'created 0 b', 'cleared_once 0 a', 'null_output 0', 'after_null_output 0 a',
        'cleared_twice 0 none', 'empty_pop 201 a', 'after_destroy_duplicate 0 b',
        'pop_after_destroy 0 b', 'after_pop 0 a']


def replay(build, config, compiler):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / 'stage', work / 'relocated package'
        subprocess.run(['cmake', '--install', build, '--config', config, '--prefix', stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob('lib*/libcuda_emulator_sim.a'))
        assert len(archives) == 1, archives
        exe = work / 'probe'
        subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                        '-I', package / 'include/cuda-emulator/include',
                        HERE / 'probe.cpp', archives[0], '-pthread', '-o', exe], check=True)
        actual = subprocess.check_output([exe], timeout=30)
        golden = (HERE / 'gb10.txt').read_bytes()
        check_oracle(golden)
        if actual != golden:
            raise AssertionError(''.join(difflib.unified_diff(
                golden.decode().splitlines(True), actual.decode().splitlines(True),
                fromfile='GB10', tofile=config)))
        print(f'{config} matched {len(golden)} GB10 bytes')


if __name__ == '__main__':
    replay(*sys.argv[1:])
