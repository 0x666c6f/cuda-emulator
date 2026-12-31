# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

from collections import Counter
import difflib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BIG = 1 << 31


class Graph:
    """What a graph holds: references to objects, and copies of child graphs."""

    def __init__(self, nodes=1, holds=(), kids=()):
        self.nodes, self.holds, self.kids = nodes, Counter(holds), list(kids)

    def all(self):
        total = Counter(self.holds)
        for k in self.kids:
            total.update(k.all())  # keeps numbers below zero
        return Counter({name: n for name, n in total.items() if n})

    def shape(self):
        return self.nodes, [k.shape() for k in self.kids]

    def copy(self, holds=True, kids_hold=True):
        return Graph(self.nodes, self.holds if holds else (), [k.copy(kids_hold, kids_hold) for k in self.kids])


def play(text, wrong):
    count, ran, graphs, execs, out = Counter(), Counter(), {}, {}, ''

    def add(refs, sign=1):
        for name, n in refs.items():
            assert not ran[name], f'{text}: uses {name} after its end'
            count[name] += sign * n
            hit = count[name] <= 0 if wrong == 'below' else count[name] == 0
            if sign < 0 and hit and not ran[name]:
                ran[name] += 1

    def copy(g):
        new = g.copy(wrong != 'share', wrong not in ('share', 'flat'))
        add(new.all())
        return new

    def swap(old, new):
        """An update of old from new. Returns what old holds after it."""
        if old.shape() != new.shape():
            return old, 910
        if wrong == 'update':
            return old, 0
        new = copy(new)
        add(old.all(), -1)
        return new, 0

    for step in text.split(';'):
        op, a, *rest = step.split()
        r = 0
        n = int(rest[-1]) if op in ('new', 'keep', 'drop', 'give', 'move', 'take') else 1
        if n == 0 or n >= BIG and op != 'new':
            r = 1
        elif op == 'new':
            count[a] = n
        elif op in ('keep', 'drop'):
            add({a: n}, 1 if op == 'keep' else -1)
        elif op in ('give', 'move'):
            graphs[a].holds[rest[0]] += n
            if op == 'give':
                add({rest[0]: n})
        elif op == 'take':
            held = graphs[a].holds
            if wrong == 'held' and held[rest[0]] < n:
                r = 1
            else:
                held[rest[0]] -= n  # below zero: the end of the graph gives them back
                if wrong == 'clamp':
                    held[rest[0]] = max(0, held[rest[0]])
                add({rest[0]: n}, -1)
        elif op in ('graph', 'graph2'):
            graphs[a] = Graph(1 if op == 'graph' else 2)
        elif op == 'clone':
            graphs[a] = copy(graphs[rest[0]])
        elif op == 'child':
            graphs[a].kids.append(copy(graphs[rest[0]]))
        elif op == 'remove':
            add(graphs[a].kids.pop().all(), -1)
        elif op == 'free':
            add(graphs.pop(a).all(), -1)
        elif op == 'exec':
            execs[a] = copy(graphs[rest[0]])
        elif op == 'end':
            add(execs.pop(a).all(), -1)
        elif op == 'update':
            execs[a], r = swap(execs[a], graphs[rest[0]])
        elif op == 'setchild':
            execs[a].kids[0], r = swap(execs[a].kids[0], graphs[rest[1]])
        out += f' {op}={r}/{ran["A"]}{ran["B"]}'
    return out + '\n'


def expected(wrong=None):
    cases = re.findall(r'^CASE\("(.*)"\)$', (HERE / 'cases.inc').read_text(), re.M)
    text = ''
    for api in ('driver', 'runtime'):
        text += api + ' create good 0 set'
        text += ''.join(f' {name} 1 kept' for name in 'no_destructor count_0 flags_0 flags_2 flags_3'.split()) + ' no_output 1\n'
        for i, case in enumerate(cases):
            try:
                text += f'{api} {i}' + play(case, wrong)
            except AssertionError:
                if not wrong:
                    raise
                text += ' uses a dead object\n'
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # copies hold nothing, only the outer copy holds, an end below zero, no swap on update, an error or nothing owed
    # for a release of more than the graph holds
    for wrong in ('share', 'flat', 'below', 'update', 'held', 'clamp'):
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
        run = subprocess.run([exe, '0'], timeout=60, stdout=subprocess.PIPE, text=True)
        if run.stdout != golden or run.returncode != 0:
            raise AssertionError(f'exit {run.returncode}\n' + ''.join(difflib.unified_diff(
                golden.splitlines(True), run.stdout.splitlines(True), fromfile='GB10', tofile=config, n=0)))
        print(f'{config} matched {len(golden)} GB10 bytes')


if __name__ == '__main__':
    replay(*sys.argv[1:])
