# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


OPS = {
    'write': ('set8 set16 set32 set2d set8_async h2d h2d_async d2d_dst copy2d_dst copy3d_dst '
              'rt_set rt_set3d rt_h2d').split(),
    'read': 'd2h d2h_async d2d_src copy2d_src copy3d_src rt_d2h'.split(),
}


def expected(read='rw', write='w', pages=2):
    """n, r, w: access of a page. h: no mapping. Every page touched has to allow the access, or nothing moves."""
    rows = []
    for pair in [a + b for a in 'nrw' for b in 'nrwh']:
        for place in ('in', 'cross'):
            touched = pair[:1] if place == 'in' else pair[:pages]
            for kind, ops in OPS.items():
                ok = all(p in (write if kind == 'write' else read) for p in touched)
                rows += [f'{pair} {place} {op} {0 if ok else 1} {"done" if ok else "untouched"}' for op in ops]
    return '\n'.join(rows) + '\n'



def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules'
    assert golden != expected(write='rw'), 'writes to read-only pages must differ'
    assert golden != expected(read='nrw'), 'reads of pages without access must differ'
    assert golden != expected(pages=1), 'a check of the first mapping alone must differ'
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
