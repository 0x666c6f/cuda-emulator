# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
TOP = 1 << 64
TOTAL = 1 << 40  # more than any GB10 has


def one(name, r, made, keeps):
    return f' {name} {r} ' + ('kept' if r and keeps else 'set' if not r and made else 'null')


def expected(keeps=False, exact=False):
    """keeps: a call that fails leaves its output alone. exact: sizes past 2^64 are too large, and not what is left of them."""
    text = ''
    names = 'device managed host hostalloc async pool'.split()
    for n in (64, 0, 1 << 50, TOP - 1):
        text += f'size {n:x}'
        for api in ('driver', 'runtime'):
            text += f' {api}'
            for name in names:
                r = 2 if n > TOTAL else int(n == 0 and api == 'driver' and name in ('device', 'managed'))
                text += one(name, r, n, keeps)
        text += '\n'
    for n in (64, 0):  # the Runtime does not look at the flags of nothing
        text += f'flags {n}' + one('managed', 1, n, keeps) + one('hostalloc', 1, n, keeps)
        text += one('runtime_managed', int(n > 0), n, keeps) + one('runtime_hostalloc', int(n > 0), n, keeps) + '\n'
    for when, r in (('not_initialized', 3), ('no_context', 201)):
        call = when + ''.join(one(name, r, 1, keeps) for name in 'device managed host hostalloc pitch'.split()) + ' 0\n'
        text = call + text if r == 3 else text + call
    for line in re.findall(r'^PITCHED\((.*)\)$', (HERE / 'cases.inc').read_text(), re.M):
        w, h, d, e = [int(x, 0) for x in line.split(',')]
        text += f'pitched {w:x} {h:x} {d:x} {e}'
        wide = (w + 511) // 512 * 512

        def result(count):
            size = wide * count
            if exact and size >= TOP:
                return 2
            size = wide % TOP * count % TOP
            return 1 if size == 0 else 2 if size > TOTAL else 0
        bad = not (w and h) or e not in (4, 8, 16)
        r = 1 if bad else result(h)
        text += one('driver', r, 1, keeps) + f' {0 if bad else wide % TOP:x}'
        r = result(h) if w and h else 0
        text += one('runtime', r, w and h, keeps) + f' {wide % TOP if w and h else 0:x}'
        rows = h * d % TOP
        r = result(rows) if w and rows else 0
        text += one('3d', r, w and rows, keeps) + (f' {wide % TOP:x} 7 7' if r else f' {wide % TOP if w and rows else 0:x} {w:x} {h:x}') + '\n'
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    assert golden != expected(keeps=True), 'outputs that a failed call leaves alone must differ'
    assert golden != expected(exact=True), 'sizes that do not wrap must differ'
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
