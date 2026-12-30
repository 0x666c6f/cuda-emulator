# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
G = 2 << 20
S = 2 * G
LOCATIONS = (0, 1, 2, 3, 4, 99)  # device 1, host 2, NUMA node 3


def expected(wrong=None):
    text = ''
    for to in 'free odd small taken half before gone null'.split():
        for size in (S, 0, G, S + 1, 2 * S):
            text += f"map {'free odd small taken half before gone null'.split().index(to)} {size:x}"
            for offset in (0, 1, G):
                for bad in range(3):
                    place = 0 if to == 'free' else 1
                    shape = 801 if offset or size != S else 0
                    r = place or shape if wrong == 'place' else shape or place
                    text += f" {1 if bad or to == 'null' or not size else r}"
            text += '\n'

    entries = [(1, 0, 3), (1, 0, 1), (1, 0, 0), (1, 0, 2), (1, 7, 3), (1, -1, 3), (0, 0, 3),
               (99, 0, 3), (4, 0, 3), (2, 0, 3), (2, 7, 1), (2, 0, 2), (3, 0, 3), (3, 7, 1), (2, 0, 0), (3, 7, 0)]

    def access(entry_list, mapped=True):
        """The list is checked first. Then each entry applies, up to the first one that gives the host access."""
        now = 3
        for kind, number, flags in entry_list:
            if kind not in (1, 2, 3) or kind == 1 and number or flags == 2:
                return ' 1/3'
        if not mapped:
            return ' 1/3'
        for kind, number, flags in entry_list:
            if kind != 1 and flags == 0:
                continue
            if kind != 1:
                return f" 801/{3 if wrong == 'atomic' else now}"
            now = flags
        return f' 0/{now}'
    for i, a in enumerate(entries):
        text += f'set {i}' + access([a]) + access([a], False) + ''.join(access([a, b]) for b in entries) + '\n'
    some = [entries[i] for i in (0, 1, 9)]
    for i, a in zip((0, 1, 9), some):
        text += f'set3 {i}' + ''.join(access([a, b, c]) for b in some for c in some) + '\n'

    for i in (0, 1, 9, 14):  # each mapping gets the whole list before the next one
        text += f'two {i}'
        for j in (0, 1, 9, 14):
            now = [0, 0]
            r = 0
            for m in (0, 1):
                for kind, _, flags in (entries[i], entries[j]):
                    if kind == 1 and not r:
                        now[m] = flags
                        if wrong == 'first':
                            now = [flags, flags]
                    elif flags:
                        r = 801
            text += f' {r}/{now[0]}/{now[1]}'
        text += '\n'

    for a, flags in enumerate((3, 1, 0)):
        for kind in LOCATIONS:
            text += f'get {a} {kind}'
            for number in (0, -1, 7):
                for mapped in (True, True, False, False, None):
                    if mapped is None:
                        text += ' 1/9'
                    elif kind not in (1, 2, 3) or kind == 1 and number:
                        text += ' 101/9'
                    else:
                        text += ' 1/0' if not mapped else ' 0/0' if kind == 3 and wrong != 'numa' else f' 0/{flags}'
            text += '\n'

    text += 'align' + ''.join(' 1' if bit > 57 else ' 2' if bit > 46 else ' 1' if wrong == 'small' and bit < 21 else ' 0'
                              for bit in [*range(41), *range(47, 64)]) + '\nalign odd' + ' 1' * 6 + '\n'
    for kind in LOCATIONS:
        text += f'create {kind}'
        for number in (0, -1, 7):
            if kind == 2 or kind == 3 and number == 0:
                continue
            for pinned in (True, False, False):
                for handles in (0, 4):
                    for size in (G, G + 1):
                        for flags in (0, 1):
                            r = 1 if size != G or flags or kind != 1 else 101 if number else int(not pinned or handles == 4)
                            text += f' {r}'
        text += '\n'
    # Windows handles (2 and 4) and fabric handles (8) do not exist here. Other bits do not matter.
    text += 'handles' + ''.join(f' {int(h & 14 != 0)}' for h in range(34)) + '\nsize 1 0 2\n'
    for kind in (0, 1, 2, 99):
        text += f'granularity {kind}' + ' 1/5 0/200000 0/200000 1/5' * 9 + '\n'
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # the address before the size, a list that applies whole or not at all, access of a NUMA node, alignments below 2 MiB,
    # all mappings of a range at once
    for wrong in ('place', 'atomic', 'numa', 'small', 'first'):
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
