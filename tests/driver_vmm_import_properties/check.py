# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent

G = 2 << 20


def expected(wrong=None, data=''):
    first = '0(1 1 1 0 0)'
    taken = first if wrong == 'original' else '0(1 0 3 0 0)'  # memory of the host, without handle types
    text = ''
    for size in (G, 2 * G):
        text += f'import {size:x} 0 0 own 111 first {first} a {taken} b {taken} export {"0 9" if wrong == "again" else "1 -1"}\n'
        text += f'map {size:x} 1 0{data} retained 1 c {taken}\n'
        gone = ' 999' if wrong == 'handle' else f' 0 c {taken}'
        text += f'first_gone {size:x}{gone} all_gone{gone}{data}\n'
    text += 'descriptor' + ' 999' * 5 + ' kept 1\ntype'
    for kind in (0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 32):
        known = 1 if wrong == 'type' else 801
        r = {1: (0, 999), 2: (known, known), 4: (known, known)}.get(kind, (1, 1))
        text += f' {r[0]}/{r[1]}/1'
    return text + '\nnot_shared 1 7\n'


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # an import like the original, one that can be exported, one that needs the first handle, Windows types as unknown
    for wrong in ('original', 'again', 'handle', 'type'):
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
        run = subprocess.run([exe, 'bytes'], timeout=60, stdout=subprocess.PIPE, text=True, check=True)
        assert run.stdout == expected(data=' bytes 0 1 2 3 4 5 6 7 8'), run.stdout
        print(f'{config} matched {len(golden)} GB10 bytes')


if __name__ == '__main__':
    replay(*sys.argv[1:])
