# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


#            register  unregister  device pointer  flags
PLACES = {
    'device': (1, 1, 'same', None), 'device_inside': (1, 1, 'same', None), 'pool': (1, 1, 'same', None),
    'managed': (1, 1, None, 2), 'managed_inside': (1, 1, None, 2), 'pinned': (1, 1, 'same', 2), 'pinned_inside': (1, 1, 'same', 2),
    'mapped': (1, 1, 'same', 3), 'reserved': (1, 713, 'same', None),
    'registered_inside': (712, 1, 'same', 2), 'host': (0, 713, 'same', None),
}


def expected(only_known_pointers=False, not_registered_inside=False):
    out = []
    for name, (register, unregister, pointer, flags) in PLACES.items():
        if only_known_pointers and flags is None:
            pointer = None
        if not_registered_inside and unregister == 1:
            unregister = 713
        got = '0 same' if pointer else '1 null'
        seen = '1 kept' if flags is None else f'0 {flags}'
        for api in ('driver', 'runtime'):
            out.append(f'{name} {api} register {register} unregister {unregister} pointer {got} flags {seen}')
    out += [f'registered_{flags} driver 0 {2 | flags} runtime 0 {2 | flags}' for flags in (0, 1, 2, 3)]
    return '\n'.join(out + ['null driver 0 null runtime 1 kept', 'pointer_flag 1', 'runs_into_device 1', 'copy 0 1',
                            'end 1 712 0 713 0']) + '\n'


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules'
    assert golden != expected(only_known_pointers=True), 'no device pointer for memory of the host must differ'
    assert golden != expected(not_registered_inside=True), 'NOT_REGISTERED for all memory that is not registered must differ'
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
        run = subprocess.run([exe], timeout=60, stdout=subprocess.PIPE, text=True)
        if run.stdout != golden or run.returncode != 0:
            raise AssertionError(f'exit {run.returncode}\n' + ''.join(difflib.unified_diff(
                golden.splitlines(True), run.stdout.splitlines(True), fromfile='GB10', tofile=config, n=0)))
        print(f'{config} matched {len(golden)} GB10 bytes')


if __name__ == '__main__':
    replay(*sys.argv[1:])
