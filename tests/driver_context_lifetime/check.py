# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
NO_CONTEXT, DESTROYED, INVALID, HANDLE, BAD_DEVICE = 201, 709, 1, 400, 101


class Program:
    """The stack of current contexts and the references to the primary context P. A and B are always there."""

    def __init__(self, wrong=None):
        self.wrong = wrong
        self.stack, self.count, self.active, self.held = [], 0, False, False

    def top(self):
        return self.stack[-1] if self.stack else None

    def place(self, context):
        self.stack[-1:] = [context]

    # driver
    def driver(self):
        if self.top() == 'P' and not self.active:
            return DESTROYED
        return 0 if self.stack else NO_CONTEXT

    def retain(self):
        self.count += 1
        self.active = True
        return 0

    def release(self):
        if not self.count:
            return 0 if self.wrong == 'release' else NO_CONTEXT
        self.count -= 1
        if not self.count:
            self.active = False
        return 0

    def reset(self):
        self.active = False
        if self.wrong == 'count':
            self.count = 0
        if self.wrong == 'stack':
            self.stack = [c for c in self.stack if c != 'P']
        return 0

    def pop(self):
        return self.stack.pop() if self.stack else None

    # runtime
    def take(self):
        if not self.held or not self.active and not self.count or self.wrong == 'again' and not self.active:
            self.count += 1
        self.held = self.active = True

    def runtime(self):
        if self.top() in (None, 'P'):
            self.take()
            self.place('P')
        return 0

    def set_device(self):
        if self.wrong == 'keep' and self.stack:
            return self.runtime()
        self.take()
        self.place('P')
        return 0

    def device_reset(self):
        if self.top() == 'P' and self.active:
            if self.held:
                self.release()
            self.held = self.active = False
        return 0

    def show(self):
        return f" <{''.join(self.stack)}> {int(self.active)}"


def expected(wrong=None):
    text = (f'before cuInit 3 3 3 3 3\npop from nothing 201 output kept 201, push none 1, release {0 if wrong == "release" else 201} '
            'reset 0 active 0\nflags after the last release 0 0\n')
    p = Program(wrong)
    text += 'cudaGetDevice 0 0' + p.show()
    p.set_device()
    text += ' cudaSetDevice 0' + p.show()
    p.release()
    text += ' released' + p.show() + '\n'

    def made():  # the context of something that the runtime makes
        p.runtime()
        return f' of {p.top()} 0'

    def driver():
        return f' {p.driver()}'

    def always(r):
        return lambda: f' {r}'

    calls = {
        'cudaGetDevice': always(0), 'cudaSetDevice': lambda: f' {p.set_device()}', 'cudaSetDevice_bad': always(BAD_DEVICE),
        'cudaSetValidDevices': lambda: f' {p.pop() and 0 or 0}', 'cudaDeviceSynchronize': lambda: f' {p.runtime()}',
        'cudaDeviceGetLimit': lambda: f' {p.runtime()}', 'cudaMalloc': made, 'cudaMallocHost': made, 'cudaStreamCreate': made,
        'cudaEventCreate': lambda: f' {p.runtime()}', 'cudaDeviceReset': lambda: f' {p.device_reset()}', 'cuMemAlloc': driver,
        'cuCtxSynchronize': driver, 'cuCtxGetLimit': driver, 'cuCtxGetDevice': lambda: f' {0 if p.stack else NO_CONTEXT}',
        'cuCtxGetFlags': lambda: f' {0 if p.stack else NO_CONTEXT}', 'cuCtxGetApiVersion': driver, 'cuCtxGetId': driver,
        'cuStreamCreate': driver, 'cuCtxSetCurrent_none': lambda: f' {p.pop() and 0 or 0}', 'cuCtxPushCurrent_none': always(INVALID),
        'cuCtxDestroy_P': always(NO_CONTEXT), 'cuDevicePrimaryCtxRelease': lambda: f' {p.release()}',
        'cuDevicePrimaryCtxReset': lambda: f' {p.reset()}', 'cuDevicePrimaryCtxRetain': lambda: f' {p.retain()}'}
    for on in (False, True):
        for name, call in calls.items():
            for stack in ('', 'A', 'P', 'AB', 'PA', 'AP'):
                if p.active and not on:
                    p.reset()
                if not p.active and on:
                    p.retain()
                p.stack = list(stack)
                text += f"{'active' if on else 'inactive'} {name} <{stack}>" + call() + p.show() + '\n'

    text += 'flags of an inactive context 0 0 0 0\n'
    parts = {'retain': p.retain, 'cudaSetDevice': p.set_device, 'cudaMalloc': p.runtime, 'reset': p.reset, 'release': p.release,
             'cudaDeviceReset': p.device_reset, 'current': lambda: p.place('P')}

    def clear():
        p.stack = []
        while p.count:
            p.release()
        p.reset()

    for use in '''retain retain_twice cudaSetDevice cudaSetDevice_twice cudaMalloc cudaSetDevice_retain retain_cudaSetDevice
                  retain_cudaMalloc retain_current_cudaMalloc retain_reset cudaSetDevice_reset cudaSetDevice_reset_cudaSetDevice
                  cudaSetDevice_reset_cudaMalloc cudaSetDevice_cudaDeviceReset cudaSetDevice_cudaDeviceReset_cudaSetDevice
                  cudaSetDevice_release_cudaSetDevice cudaSetDevice_release_retain_cudaSetDevice
                  cudaSetDevice_cudaDeviceReset_retain_current_cudaMalloc retain_twice_reset_cudaSetDevice'''.split():
        clear()
        before = None
        for part in use.split('_'):
            before = before if part == 'twice' else parts[part]
            before()
        text += f'references {use}' + ''.join(f' {p.release()}{p.show()}' for _ in range(4)) + '\n'

    clear()
    text += 'numbers'
    for i in range(4):
        text += f' 1 {int(not p.active)}'
        p.retain()
        p.release() if i % 2 else p.reset()
    text += '\nothers after a reset 0 0 A B\n'
    for current in 'ABP':
        streams = ['A', 'B', 'P', current, current]
        for i, stream in enumerate(streams):
            text += f'events <{current}> stream {i} 0 {stream}'
            for event in 'ABP':
                r = 0 if event == stream or wrong == 'events' else HANDLE
                text += f' {r} {r} 0'
            text += '\n'
        pairs = [0 if a == b or wrong == 'events' else HANDLE for a in 'ABP' for b in 'ABP']
        text += f'times <{current}>' + ''.join(f' {r} {r}' for r in pairs) + ' contexts' + ''.join(f' {r} 0' for r in pairs) + '\n'
    for i in range(3):
        text += f"recording, event {i}: {HANDLE if i and wrong != 'events' else 0} 1 0\n"

    p.retain()  # for the stream and the event of the primary context
    clear()
    state = 1

    def below(n):
        nonlocal state
        state = (state * 1103515245 + 12345) % 2**32
        return state // 65536 % n

    for step in range(300):
        what = below(14)
        r, out = 0, None
        if what < 3:
            p.stack.append('ABP'[what])
        elif what < 6:
            p.place('ABP'[what - 3])
        elif what == 6:
            out = p.pop()
            r = 0 if out else NO_CONTEXT
        elif what == 7:
            p.pop()
        elif what == 11:
            r = p.driver() if below(4) else p.reset()
        elif what == 13:
            r = p.driver() if below(3) else p.device_reset()
        else:
            r = {8: p.set_device, 9: p.retain, 10: p.release, 12: p.runtime}[what]()
        text += f"step {step}: {what} {r} {out or 'none'}{p.show()}\n"
        p.stack = p.stack[-6:]
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # releases that always work, a reset that takes the references or the primary context off the stack, a reference of the
    # runtime for each start, cudaSetDevice that keeps another context, events that fit each stream
    for wrong in ('release', 'count', 'stack', 'again', 'keep', 'events'):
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
