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


BLANK = digest(bytes(SIZE))
TOP = 1 << 64


def rows(at, x, y, z, pitch, height, w, h, d):
    """Offsets of the rows of a box in its buffer, modulo 2^64."""
    pitch = pitch or x + w
    return [(at + x + (y + j + (z + k) * height) * pitch) % TOP for k in range(d) for j in range(h)]


def filled(starts, row, value):
    data = bytearray(SIZE)
    for a in starts:
        data[a:a + row] = (value * row)[:row]
    return digest(data)


def copied(a, b, w):
    data = bytearray(SIZE)
    for f, t in zip(a, b):
        data[t:t + w] = SOURCE[f:f + w]
    return digest(data)


def inside(starts, w):
    return max(starts) + w <= SIZE


def now(how, r, data):
    return f' {how} {r} {BLANK if r else data}'


def recorded(r, empty, data, made=0):
    n = 0 if r or empty else 1
    return f' recorded {r} nodes {n} made {made} {data if n and not made else BLANK}'


def set_calls(ways, bad, late, empty, data, old, asynchronous=True):
    """bad: refused at once. late: refused at once, but recorded, and then refused when the graph is instantiated."""
    if empty:
        bad = late = 0
        data = BLANK
    if old:  # sets that a graph records are looked at like the others
        bad, late = bad or late, 0
    r = int(bad or late)
    text = now(ways, r, data) + (now('async', r, data) if asynchronous else '')
    return text + recorded(int(bad), empty, data, int(late))


def expected(row_has_pitch=False, looks_at_empty=False, recorded_like_others=False):
    """row_has_pitch: the pitch of a single row to set counts. looks_at_empty: so do the kinds of empty copies.
    recorded_like_others: a recorded set is refused at once."""
    text = ''
    for name, (at, pitch, w, h) in cases('SET'):
        text += f'set {name}'
        for how, e in (('8', 1), ('16', 2), ('32', 4), ('runtime', 1)):
            single, row, empty = h == 1 and not row_has_pitch, w * e, not (w and h)
            bad = bool(at > 0 and at % e) or (not single and (pitch < row or pitch % e != 0))
            starts = [at + y * pitch for y in range(h)]
            late = not bad and not empty and (at < 0 or not inside(starts, row))
            data = BLANK if bad or late or empty else filled(starts, row, (5).to_bytes(e, 'little'))
            text += set_calls(how, bad, late, empty, data, recorded_like_others)
        text += '\n'
    for name, (at, n) in cases('RUN'):
        text += f'run {name}'
        for how, e in (('8', 1), ('16', 2), ('32', 4), ('runtime', 1)):
            bad = bool(at > 0 and at % e)
            late = not bad and n and (at < 0 or at + n * e > SIZE)
            data = BLANK if bad or late or not n else filled([at], n * e, (5).to_bytes(e, 'little'))
            text += set_calls(how, bad, late, not n, data, recorded_like_others, asynchronous=False)
        text += '\n'
    for name, (at, pitch, height, w, h, d) in cases('SOLID'):
        empty, single = not (w and h and d), h == d == 1 and not row_has_pitch
        bad = h > height or (not single and w > pitch)
        starts = [] if empty or bad else rows(at, 0, 0, 0, pitch, height, w, h, d)
        late = not bad and not empty and (at < 0 or not inside(starts, w))
        data = BLANK if bad or late or empty else filled(starts, w, b'\5')
        line = set_calls('runtime', bad, late, empty, data, recorded_like_others)
        if name == 'layers':  # a gap between the layers makes a node of each
            line = line.replace('nodes 1', 'nodes 2')
        text += f'solid {name}' + (line.partition(' recorded')[0] if pitch > 2 * SIZE else line) + '\n'

    def side(s, w, h, d):
        at, x, y, z, pitch, height = s
        if at < 0:
            return 1
        if (h > 1 or d > 1) and pitch < w or d > 1 and height < h:
            return 12
        if pitch and x + w > pitch or height and y + h > height:
            return 1
        return 0 if inside(rows(at, x, y, z, pitch, height, w, h, d), w) else -1  # after both sides

    def copy(what, name, a, b, w, h, d, kind, pitch_first):
        empty = not (w and h and d)
        if empty and not (looks_at_empty and kind > 4):
            r = 0
        elif pitch_first and h > 1 and (a[4] < w or b[4] < w):
            r = 12
        elif kind > 4:
            r = 21
        else:
            found = [side(s, w, h, d) for s in (a, b)]
            r = next((c for c in found if c > 0), int(-1 in found))
        data = BLANK if r or empty else copied(rows(*a, w, h, d), rows(*b, w, h, d), w)
        whole = f'{what} {name}' + now('runtime', r, data) + now('async', r, data)
        return whole + ('' if a[4] > 2 * SIZE else recorded(r, empty, data)) + '\n'

    for name, (a, b, spitch, dpitch, w, h, kind) in cases('FLAT'):
        text += copy('flat', name, (a, 0, 0, 0, spitch, 0), (b, 0, 0, 0, dpitch, 0), w, h, 1, kind, True)
    for name, v in cases('BOX'):
        text += copy('box', name, v[:6], v[6:12], *v[12:], False)
    for name, (a, b, n, kind) in cases('LINE'):
        text += copy('line', name, (a, 0, 0, 0, 0, 0), (b, 0, 0, 0, 0, 0), n, 1, 1, kind, False)
    for name, (a, b, at, x, w, h, d) in cases('TYPE'):
        text += f'type {name}'
        for how, layers in (('2d', 1), ('3d', d)):
            empty = not (w and h and layers)
            r = int(not empty and (at < 0 or a not in (1, 2, 4) or b not in (1, 2, 4) or x + w >= TOP))
            data = BLANK if r or empty else copied([at + x], [0], w)
            text += now(how, r, data) + now('async', r, data) + recorded(r, empty, data)
        text += '\n'
    word, half = bytes([4, 3, 2, 1]), bytes([2, 1])
    left = [(word * 3), (half * 3), (word * 3), b'']
    return text + 'wrapped' + ''.join(now(how, 0, digest(v + bytes(SIZE - len(v)))) for how, v in zip(('32', '16', 'row32', 'none'), left)) + '\n'

def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    assert golden != expected(row_has_pitch=True), 'a pitch that counts for a single row must differ'
    assert golden != expected(looks_at_empty=True), 'empty copies with a kind that counts must differ'
    assert golden != expected(recorded_like_others=True), 'recorded sets that are refused at once must differ'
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
        run = subprocess.run([exe, 'refused'], timeout=60, stdout=subprocess.PIPE, text=True)
        ways = 'rows8 rows32 set2d set3d copy2d many all8 all driver2d'.split()
        assert run.returncode == 0 and run.stdout == 'refused' + ''.join(now(how, 1, BLANK) for how in ways) + '\n', run.stdout
        print(f'{config} matched {len(golden)} GB10 bytes')


if __name__ == '__main__':
    replay(*sys.argv[1:])
