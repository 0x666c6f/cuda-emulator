# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


M = 1 << 20
SOME = 4 * M + 1
#         kind        size      offset  piece size
PLACES = {
    'device': ('device', 64, 0, 2 * M), 'device_inside': ('device', 64, 7, 2 * M), 'device_large': ('device', SOME, 3 * M, 6 * M),
    'managed': ('managed', 64, 0, 2 * M), 'managed_large': ('managed', SOME, 3 * M, 6 * M),
    'pinned': ('host', 64, 0, 2 * M), 'pinned_large': ('host', SOME, 3 * M, 6 * M), 'registered': ('host', 5000, 9, 8192),
    'pool_start': ('pool', 40 * M, 5, 32 * M), 'pool_second_piece': ('pool', 40 * M, 35 * M, 32 * M),
    'pool_gone': ('pool', 40 * M, 5, 32 * M), 'unknown': (None, 0, 9, 0), 'null': (None, 0, 0, 0),
}


def expected(one_piece=False, pools_are_device=False):
    out = []
    for name, (kind, size, offset, piece) in PLACES.items():
        here = 'null' if name == 'null' else f'p+{offset}'
        plain = kind == 'device' or (pools_are_device and kind == 'pool')
        if kind is None:
            value = dict.fromkeys(range(1, 22), 0)
            value.update({3: here, 4: here, 9: -1, 11: 'kept', 12: 'kept', 16: 3})
            if name == 'null':
                value.update({3: 0, 4: 0})
        else:
            first = 0 if one_piece or kind != 'pool' else offset // piece * piece
            first = -100 if name == 'registered' else first
            value = {1: 0 if kind == 'pool' else 'context', 2: 1 if kind == 'host' else 2, 3: here, 4: here if kind in ('host', 'managed') else 0,
                     6: int(kind == 'managed'), 7: 'id', 8: int(kind == 'managed'), 9: 0, 10: int(plain), 11: 'p+0', 12: size, 13: 1, 14: int(kind == 'pool'),
                     15: 0, 16: 3, 17: 'pool' if kind == 'pool' else 0, 18: piece, 19: f'p{first:+d}', 20: 'id', 21: int(plain)}
        for a in range(1, 22):
            if a != 5:
                one = '1 kept' if kind is None else f'{int(a == 4 and value[4] == 0)} {value[a]}'
                out.append(f'{name} {a} {one} list 0 {value[a]}')
    out.append('pieces same_allocation 1 other_allocation 0 same_pool_piece 1 other_pool_piece 0')
    return '\n'.join(out) + '\n'


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules'
    assert golden != expected(one_piece=True), 'one piece for a large pool allocation must differ'
    assert golden != expected(pools_are_device=True), 'pool memory that is like memory of cuMemAlloc must differ'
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
