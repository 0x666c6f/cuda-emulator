# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
STACK, FIFO, HEAP, SYNC_DEPTH, PENDING, L2_FETCH, L2_SIZE, SHARED, CIG, CIG_FALLBACK = range(10)
MAP_HOST, SYNC_MEMOPS = 8, 128


class Context:
    def __init__(self, flags, wrong):
        self.flags, self.wrong, self.sync = flags, wrong, 0
        self.values = {STACK: 1024, FIFO: 2359296, HEAP: 8388608, PENDING: 2048, L2_FETCH: 64, L2_SIZE: 4718592,
                       SHARED: 101376, CIG: 0}
        self.stack = 1024

    def get(self, limit):
        if limit in (SYNC_DEPTH, CIG_FALLBACK):
            return '215:7'
        return f'0:{self.values[limit]}' if limit in self.values else '1:7'

    def set(self, limit, size):
        if limit in (SYNC_DEPTH, CIG_FALLBACK):
            return 215
        if limit not in self.values or limit == L2_FETCH and size > 128:
            return 1
        if limit in (SHARED, CIG):
            return 800
        unit = {STACK: 16, FIFO: 256, HEAP: 65536, L2_SIZE: 1536 * 1024}.get(limit, 1)
        least = {FIFO: 384 * 1024, HEAP: 4 << 20, PENDING: 32}.get(limit, 0)
        value = size if self.wrong == 'raw' else max(-(-size // unit) * unit, least)
        if limit == PENDING and self.wrong != 'ceiling':
            value = min(value, 599186)
        if limit == STACK and self.wrong != 'stack':
            value, self.stack = (size if value == self.stack else value), value
        self.values[limit] = value
        return 0

    def limits(self):
        return ''.join(' ' + self.get(limit) for limit in range(11)) + '\n'


class Device:
    def __init__(self, wrong):
        self.wrong, self.flags, self.primary = wrong, 0, None

    def activate(self):
        self.primary = Context(self.flags | MAP_HOST, self.wrong)

    def state(self):
        return self.flags | (self.primary.sync if self.primary else 0)

    def assign(self, flags):
        self.flags = flags & ~MAP_HOST
        if self.primary:
            self.primary.flags, self.primary.sync = flags | MAP_HOST, 0

    def show(self, current):
        return (f' state {self.state()} {int(self.primary is not None)} context ' + (f'0:{current.flags}' if current else '201:99') +
                f' device 0:{current.flags if current else self.state() | MAP_HOST}\n')


def valid(flags, wrong=None):
    return flags < 256 and (flags & 7 in (0, 1, 2, 4) or wrong == 'schedule')


def expected(wrong=None):
    device = Device(wrong)
    text = ('before cuInit 3 3 3 3 3 3\nno context 201 201 201 201 201 201, bad arguments 201 201 201\n'
            'state without an output 1 1 1\n')
    for how in (0, 1):
        device.activate()
        if how or wrong == 'always':
            device.assign(4)
        text += 'cudaInitDevice 0 current 0' + device.show(None)
        device = Device(wrong)
    values = [base + low for base in (0, 128, 256) for low in range(32)]
    for flags in values:
        good = valid(flags, wrong) and not flags & MAP_HOST
        if good:
            device.flags = flags
        text += f'primary {flags}: {int(not good)}' + device.show(None)
        device.activate()
        text += ' active' + device.show(device.primary) + ' reset 0\n'
        device = Device(wrong)
    device.activate()
    for flags in values:
        good = valid(flags, wrong)
        text += f'create {flags}: {int(not good)}' + device.show(Context(flags, wrong) if good else device.primary)
    own = Context(9, wrong)
    text += 'fresh primary' + device.primary.limits() + 'fresh own' + own.limits()

    for limit in range(-1, 12):
        for size in (0, 1, 15, 16, 17, 31, 32, 33, 128, 129, 1000, 1008, 1020, 1024, 65536, 393215, 393217, 1572864, 1572865,
                     4194304, 4194305, 8000000):
            if limit == STACK and size > 65536:
                continue
            text += f'limit {limit} {size}:'
            for _ in ('driver', 'runtime'):
                text += f' {own.set(limit, size)} {own.get(limit)}={own.get(limit)}'
            text += ' null 1 1\n'

    state = 1

    def below(n):
        nonlocal state
        state = (state * 1103515245 + 12345) % 2**32
        return state // 65536 % n

    for step in range(300):
        mine, runtime = below(2), below(2)
        limit = 0 if below(3) else below(7)
        if limit == STACK:
            size = below(100)
        elif limit == L2_FETCH:
            size = below(140)
        else:
            size = below(8) * 1000000
            size += below(30000)
        context = own if mine else device.primary
        text += f'step {step}: {mine} {runtime} {limit} {size} {context.set(limit, size)}' + context.limits()

    for step in range(400):
        which, call, high = below(3), below(4), below(9)
        flags = below(32) + (256 if high == 0 else 128 if high < 3 else 0)
        how = below(5)
        current = (device.primary, own, None)[which]
        good = valid(flags, wrong)
        if call == 0:
            r = 201 if not current else int(not good)
            if not r:
                current.flags = flags & ~MAP_HOST | current.flags & MAP_HOST if wrong != 'host' else flags
                current.sync = flags & SYNC_MEMOPS if wrong != 'sync' else 0
        elif call == 1:
            r = int(not good or bool(flags & MAP_HOST))
        elif call == 2:
            r = 1 if not good else 49 if current is own and wrong != 'foreign' else 0
        else:
            r = int(bool(how & 1) and not good)
        if r == 0 and (call in (1, 2) or call == 3 and (how & 1 or wrong == 'always')):
            device.assign(flags)
        text += f'flags {step}: {which} {call} {flags} {how} {r}' + device.show(current)
    text += 'bad device 101 101 101 null 1 1\n'

    cache = 0
    for config in (-1, 0, 1, 2, 3, 4):
        r = int(not 0 <= config <= 3)
        cache = cache if r else config
        text += f'cache {config}:' + f' {r} {cache}' * 2 + '\n'
    text += 'cache of the primary context 3 null 1\n'
    device = Device(wrong)
    device.activate()
    return (text + 'after a reset, cache 0,' + device.show(device.primary) + device.primary.limits() + 'own context, still' + own.limits())


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # sizes as given, no ceiling, a stack that is always rounded, two ways to schedule, MAP_HOST as given, SYNC_MEMOPS that
    # does not show, flags of the device beside another context, flags of cudaInitDevice that always count
    for wrong in ('raw', 'ceiling', 'stack', 'schedule', 'host', 'sync', 'foreign', 'always'):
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
