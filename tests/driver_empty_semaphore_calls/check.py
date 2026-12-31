# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent

class Stream:
    def __init__(self, blocking):
        self.blocking, self.status = blocking, 1


def call(target, streams, wrong):
    """A call without semaphores on the default stream (None) or on one of the streams."""
    if target is None and wrong != 'default':
        hit = [s for s in streams if (s.blocking or wrong == 'all') and (s.status == 1 or wrong != 'once')]
        for s in hit[:1] if wrong == 'one' else hit:
            s.status = 2
        if hit:
            return 906
    if target and target.status == 2 and wrong != 'arguments':
        return 901
    return 1


def expected(wrong=None):
    text = ''.join(f'idle {i}' + ' 1,1,1,1,1,1' * 4 + '\n' for i in range(4))
    for mode in (0, 1, 2):
        for i in range(4):
            for k in range(4):
                s = [Stream(True), Stream(True), Stream(False)]
                target = None if i < 2 else Stream(True)  # its own thread's default stream, and an idle one

                def states():
                    return ' ' + ''.join(str(x.status) for x in s)
                text += f'record {mode} {i} {k} own {call(s[0], s, wrong)}' + states()
                text += f' call {call(target, s, wrong)}' + states()
                text += f' again {call(target, s, wrong)} own {call(s[0], s, wrong)} {call(s[2], s, wrong)}'
                text += ' end' + ''.join(f' {901 if x.status == 2 else 0}' for x in s) + '\n'
    for array in (0, 1):
        for params in (0, 1):
            for api in ('driver', 'runtime'):
                r = 1 if wrong == 'empty' else 0
                text += f'{array} {params} {api} add {r} {r} null 1 1 1 nodes 2 get 0 set set 0 0 0 set 0 0 other 1 1 null 1'
                text += ' launch 0 0 exec 0 0 other 1 update 0 launch 0 0\n'
    for kind in (0, 1, 9, 10, 11, 99):  # 1: opaque, 9: timeline, 10: timeline of Windows
        r = {1: 999, 10: 801}.get(kind, 1)
        text += f'import {kind} {r} {r} 1 1\n'
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # no wait of the default stream, for all streams, for one of them, arguments before the capture, no empty nodes,
    # an error only once
    for wrong in ('default', 'all', 'one', 'arguments', 'empty', 'once'):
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
