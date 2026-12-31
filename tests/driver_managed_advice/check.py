# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
KB, SIZE, PAGE = 1024, 65536, 4096
NONE, DEVICE, HOST, NUMA, NUMA_CURRENT = range(5)


class Memory:
    """Advice is kept for each page of managed memory, as a dict of what is not the default.

    Neighbours with equal advice are one piece. A walk over a range takes the piece of its page, and moves on by the length
    of that piece, also when the page is not the first of it."""

    def __init__(self, wrong, size=SIZE, kind='managed'):
        self.wrong, self.size, self.kind = wrong, size, kind
        self.page = 65536 if wrong == 'page' else PAGE
        self.pages = [{} for _ in range(0, size, self.page)]

    def bad_range(self, at, n):
        if n == 0 or self.kind == 'null':
            return True
        return self.kind != 'pageable' and (self.kind != 'managed' or at + n > self.size)

    def pieces(self, at, n):
        """The pages of each piece, within the range. They may be changed before the next piece."""
        first, last = at // self.page, (at + n - 1) // self.page
        page = first
        while page <= last:
            for change in (False, True):
                begin = end = page
                while begin and self.pages[begin - 1] == self.pages[page]:
                    begin -= 1
                while end + 1 < len(self.pages) and self.pages[end + 1] == self.pages[page]:
                    end += 1
                if not change:
                    yield self.pages[max(begin, first):min(end, last) + 1]
            page = end + 1 if self.wrong == 'end' else page + end + 1 - begin

    def advise(self, at, n, advice, kind, number):
        if advice not in range(1, 7) or kind not in (DEVICE, HOST, NUMA, NUMA_CURRENT):
            return 1
        takes_id = advice in (3, 5, 6) or self.wrong == 'id'
        if kind in (DEVICE, NUMA) and takes_id and number != 0:
            return 101 if self.wrong == 'ordinal' else 1
        if kind in (NUMA, NUMA_CURRENT):
            if advice in (5, 6) or self.wrong == 'numa':
                return 1
            return 0
        if self.bad_range(at, n):
            return 1
        if self.kind == 'managed':
            for page in (page for piece in self.pieces(at, n) for page in piece):
                if advice in (1, 2):
                    page.pop('mostly', None)
                    page.update({'mostly': 1} if advice == 1 else {})
                elif advice == 3:
                    page['preferred'] = (kind, 0 if kind == DEVICE else -1)
                elif advice == 4:
                    page.pop('preferred', None)
                else:
                    others = set() if self.wrong == 'one' else page.pop('access', set()) - {kind}
                    page['access'] = others | {kind} if advice == 5 else others
                    if not page['access']:
                        del page['access']
        return 0

    def prefetch(self, at, n, kind, number, batch=False):
        if n == 0 or self.kind == 'null' or kind not in (DEVICE, HOST, NUMA, NUMA_CURRENT):
            return 1
        if kind == DEVICE and number != 0:
            return 1 if batch else 101
        if kind == NUMA and number != 0 or self.bad_range(at, n):
            return 1
        if self.kind == 'managed':
            for page in (page for piece in self.pieces(at, n) for page in piece):
                page['prefetch'] = (kind, -1 if kind == HOST and not batch else number)
        return 0

    def query(self, at, n):
        """Attributes 1 to 8 with a list for attribute 3, or None."""
        if self.bad_range(at, n):
            return None
        pages = [piece[0] for piece in self.pieces(at, n)] if self.kind == 'managed' else [{}]
        if self.wrong == 'first':
            pages = pages[:1]

        def same(key):
            values = {page.get(key, (NONE, -2)) for page in pages}
            return values.pop() if len(values) == 1 else (NONE, -2)

        access = set.intersection(*(set(page.get('access', ())) for page in pages))
        preferred, prefetch = same('preferred'), same('prefetch')
        return [int(all(page.get('mostly') for page in pages)), preferred[1],
                [0] * (DEVICE in access) + [-1] * (HOST in access),
                prefetch[1] if prefetch[0] in (NONE, DEVICE) else -1, *preferred, *prefetch]

    def show(self, at, n):
        got = self.query(at, n)
        if got is None:
            return ' (1' + ' 77' * 10 + ')'
        return ' (0 ' + ' '.join(map(str, got[:2] + (got[2] + [-2] * 3)[:3] + got[3:])) + ')'


def expected(wrong=None):
    text = ''
    for advice in range(8):
        for kind in range(8):
            for number in (-1, 0, 1):
                m = Memory(wrong)
                if advice in (2, 4, 6):
                    m.advise(0, SIZE, advice - 1, DEVICE, 0)
                if advice == 6:
                    m.advise(0, SIZE, 5, HOST, 0)
                text += f'advise {advice} {kind} {number}' + f' {m.advise(0, SIZE, advice, kind, number)}{m.show(0, SIZE)}' * 2 + '\n'
    for kind in range(8):
        for number in (-1, 0, 1):
            text += f'prefetch {kind} {number}'
            for batch in (False, False, True, True):
                m = Memory(wrong)
                text += f' {m.prefetch(0, SIZE, kind, number, batch)}{m.show(0, SIZE)}'
            text += '\n'

    state = 1

    def below(n):
        nonlocal state
        state = (state * 1103515245 + 12345) % 2**32
        return state // 65536 % n

    m = Memory(wrong, 128 * KB)
    for step in range(400):
        ranges = []
        for _ in range(2):
            at = below(32) * 4096
            at += below(4096) if below(2) else 0
            pages, rest = below(3), below(4096)
            ranges.append((at, 1 + (pages * 4096 + rest) * (1 if below(4) else 8)))
        what = 1 + below(8)
        kind = 1 + below(4 if what > 6 else 2)
        (at, n), other = ranges
        r = m.prefetch(at, n, kind, 0) if what > 6 else m.advise(at, n, what, kind, 0)
        text += f'part {step}: {what} {kind} {at} {n} {r}, {other[0]} {other[1]}{m.show(*other)}\n'

    m = Memory(wrong)
    for advice, kind in ((1, DEVICE), (5, DEVICE), (5, HOST)):
        m.advise(0, SIZE, advice, kind, 0)
    got = [None] + m.query(0, SIZE) + [None]
    for attr in range(10):
        text += f'query {attr}'
        for size in (0, 1, 3, 4, 5, 6, 8, 12, 16):
            good = size == 4 or attr == 3 and size and size % 4 == 0
            if attr in (0, 9) or not good:
                text += ' 1:77,77,77,77'
            else:
                values = got[attr] if attr == 3 else [got[attr]]
                text += ' 0:' + ','.join(map(str, ((values + [-2] * 4)[:size // 4] + [77] * 4)[:4]))
        text += ' null 1 range 1 1 1 77\n'
    for bad in range(4):
        text += f"three {bad} {'1:77,77,77' if bad else '0:1,0,-2'} none 1\n"

    for name in ('managed', 'device', 'host', 'registered', 'pageable', 'null'):
        m = Memory(wrong, kind=name)
        for what in range(1, 8):
            text += f"{name} {what if what < 7 else 'prefetch'}"
            for kind in range(6):
                cases = [(4096, -1), (4096, 0), (4096, 1), (0, 0)] + [(SIZE + 1, 0)] * (name != 'pageable')
                for n, number in cases:
                    text += f' {m.advise(0, n, what, kind, number) if what < 7 else m.prefetch(0, n, kind, number)}'
            text += m.show(0, 4096) + '\n' if what == 7 else '\n'
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # pages of 64 KB, an id that always counts, another error for a bad id, no NUMA nodes, one processor at a time,
    # only the first piece of a range, on to the end of each piece
    for wrong in ('page', 'id', 'ordinal', 'numa', 'one', 'first', 'end'):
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
