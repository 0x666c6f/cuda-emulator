# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent

def expected(wrong=None):
    def ask(name, ours):
        text = name
        for kind in (0, 1, 2, 3, 4, 99):
            for number in (0, -1, 7):
                known = kind in (2, 3) or kind == 1 and number == 0
                if wrong == 'device':
                    known = kind == 1 and number == 0
                if ours is None:
                    text += ' 1/9'
                else:
                    text += f" {0 if ours else 1}/{3 if wrong == 'writable' and ours else 0}" if known else ' 101/9'
        return text + ' 1/9\n'
    text = ''
    for name, size in (('cuMemAlloc', 4096), ('cuMemAlloc_big', 6 << 20)):
        text += ''.join(f'{at:x} ' + ask(name, wrong != 'base' or not at) for at in (0, 1, size - 1))
    text += ask('cuMemAllocPitch', True) + ''.join(f'{at:x} ' + ask('cuMemAllocManaged', wrong != 'base' or not at) for at in (0, 1, 4095))
    text += ask('cuMemAllocManaged_host', True) + ask('cuMemAllocHost', True)
    text += ''.join(f'{flags} ' + ask('cuMemHostAlloc', True) for flags in (0, 1, 2, 4))
    for name in 'cuMemAllocAsync cuMemAllocFromPoolAsync cudaMalloc cudaMallocHost cudaMallocManaged'.split():
        text += ask(name, True)
    text += ask('malloc', False) + ''.join(f'{at:x} ' + ask('registered', wrong != 'base' or not at) for at in (0, 1, 65535))
    return text + ''.join(ask(name, ours) for name, ours in (('unregistered', False), ('stack', False), ('one', False), ('null', None), ('no_flags', None)))


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # only the device may ask, flags of memory that is writable, only the first byte belongs to an allocation
    for wrong in ('device', 'writable', 'base'):
        assert golden != expected(wrong), wrong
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
