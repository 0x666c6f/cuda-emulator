# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent

SIZE = 4096
SOURCE = bytes((i * 7 + 1) & 255 for i in range(SIZE))


def digest(data):
    h = 2166136261
    for c in data:
        h = ((h ^ c) * 16777619) & 0xffffffff
    return f'{h:08x}'


def cases(kind):
    """The rows of cases.inc with a macro name, as (name, numbers)."""
    for m in re.finditer(rf'^{kind}\((\w+), (.*)\)$', (HERE / 'cases.inc').read_text(), re.M):
        yield m[1], [int(x, 0) for x in re.findall(r'-?\b(?:0x[0-9a-fA-F]+|\d+)\b', m[2])]


def box(side, w, h, d, tight=False):
    """Addresses of the rows of one side in its buffer, or None where the box does not fit its pitch or height."""
    _, at, x, y, z, pitch, height = side
    if (pitch and x + w > pitch) or (height and y + h > height):
        return None
    pitch, height = pitch or (w if tight else x + w), height or (h if tight else y + h)
    return [at + x + (y + j + (z + k) * height) * pitch for k in range(d) for j in range(h)]


def copied(side_from, side_to, w, h, d, tight=False):
    data = bytearray(SIZE)
    for a, b in zip(box(side_from, w, h, d, tight), box(side_to, w, h, d, tight)):
        data[b:b + w] = SOURCE[a:a + w]
    return digest(data)


def expected(tight=False, unchecked=False):
    """tight: a pitch or height of 0 leaves out the offset. unchecked: offsets are not looked at."""
    blank, text = digest(bytes(SIZE)), ''
    for name, v in cases('BOX'):
        a, b, (w, h, d) = v[:7], v[7:14], v[14:]
        for flat in (False, True):
            f, t = [(s[:4] + [0, s[5], 0]) if flat else s for s in (a, b)]
            fits = box(f, w, h, 1) is not None and box(t, w, h, 1) is not None
            data = copied(f, t, w, h, 1 if flat else d, tight) if fits else blank
            r = 0 if fits or unchecked else 1
            calls = ('2d', 'unaligned', 'async') if flat else ('3d', 'async')
            text += name + ''.join(f' {c} {r} {data}' for c in calls) + f' recorded {r} nodes {1 - r} launch 0 {data}\n'
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    assert golden != expected(tight=True), 'defaults without the offset must differ'
    assert golden != expected(unchecked=True), 'offsets past the pitch or height must differ'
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
