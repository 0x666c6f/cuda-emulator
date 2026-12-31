# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected():
    """Model of six pages: a = page 0, b = page 1, c = pages 2 and 3. No mapping may be cut."""
    out, maps = [], []

    def reset():
        maps[:] = [(0, 1), (1, 1), (2, 2)]

    def row(name, start=0, size=0, bad=False):
        rc = int(bad)
        if size and not bad:
            hit = [m for m in maps if m[0] < start + size and start < m[0] + m[1]]
            rc = int(any(m[0] < start or m[0] + m[1] > start + size for m in hit))
            if not rc:
                maps[:] = [m for m in maps if m not in hit]
        pages = {p for m in maps for p in range(m[0], m[0] + m[1])}
        out.append(f'{name} {rc} ' + ''.join('m' if p in pages else '-' for p in range(6)))

    reset()
    row('start')
    row('cut_tail', 1, 2)
    row('cut_head', 3, 2)
    row('half', 2, 1)
    row('pair', 1, 3)
    for name, start, size in (('into_hole', 2, 3), ('whole_reservation', 0, 6), ('hole_only', 4, 2)):
        reset()
        row(name, start, size)
    row('all_mapped', 0, 4)
    row('again', 0, 4)
    maps.append((4, 1))
    row('hole_then_mapping', 3, 2)
    reset()
    for name in ('null', 'zero', 'wrap', 'unreserved', 'unaligned_ptr', 'unaligned_size'):
        row(name, bad=True)
    row('last', 0, 4)
    return '\n'.join(out + ['remapped 77', 'free 0', ''])



def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules'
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
