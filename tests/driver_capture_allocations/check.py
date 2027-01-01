# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent

ALLOCATIONS = '''cuMemAlloc cuMemAllocPitch cuMemAllocManaged cuMemAllocHost cuMemHostAlloc cuMemAllocAsync cuMemAllocFromPoolAsync
cudaMalloc cudaMallocPitch cudaMalloc3D cudaMalloc_nothing cudaMallocHost_nothing cudaMallocManaged_nothing cudaMallocAsync_nothing
cudaMallocManaged cudaMallocHost cudaHostAlloc cudaMallocAsync'''.split()
FREES = 'cuMemFree cuMemFree_managed cuMemFreeHost cuMemFreeAsync cudaFree cudaFreeHost cudaFreeAsync'.split()
CONTEXT = 'cuCtxSynchronize cudaDeviceSynchronize'.split()
OTHERS = '''cuStreamSynchronize cuStreamSynchronize_nb cuStreamQuery cudaStreamSynchronize cudaStreamQuery cuStreamSynchronize_thread
cuGraphInstantiate cudaGraphInstantiate'''.split()
FREE = 'cuStreamCreate cuEventCreate cuMemGetInfo'.split()  # these do not touch a recording


def expected(wrong=None):
    def refuses(name, mode, elsewhere):
        if name in FREE or name in ('cudaMalloc_nothing', 'cudaMallocHost_nothing', 'cudaMallocManaged_nothing'):
            return wrong == 'nothing' and name not in FREE and refuses('cudaMalloc', mode, elsewhere)
        if name in CONTEXT and wrong != 'context':
            return True
        return mode == 0 or mode == 1 and (not elsewhere or wrong == 'thread') or mode == 2 and wrong == 'relaxed'

    text = ''
    for name in ALLOCATIONS + FREES + ['cudaFree_null', 'cuMemFree_null'] + CONTEXT + OTHERS + FREE:
        text += name
        for _ in ('blocking', 'non-blocking'):
            for mode in (0, 1, 2):
                for elsewhere in (0, 1):
                    bad = refuses(name, mode, elsewhere)
                    text += ' 900/2/901' if bad else ' 0/1/0'
                    if name in ALLOCATIONS:
                        text += ':null' if name.endswith('_nothing') or bad and wrong != 'output' else ':kept' if bad else ':new'
                    elif name in FREES and bad:
                        text += ':lost' if wrong == 'freed' else ':alive'
        text += '\n'
    for what, name in (('alloc', 'cuMemAlloc'), ('wait', 'cuStreamQuery'), ('context', 'cuCtxSynchronize')):
        for elsewhere in (0, 1):
            text += f'several {what} {elsewhere}'
            status = {0: 1, 1: 1, 2: 1}  # one recording per mode
            for ended in (None, 0, 1, 2):
                if ended is not None:
                    text += ' end ' + ('901' if status.pop(ended) == 2 else '0')
                hit = [mode for mode in status if refuses(name, mode, elsewhere)]
                for mode in hit[:1] if wrong == 'first' else hit:
                    status[mode] = 2
                text += f" {900 if hit else 0}/{''.join(map(str, status.values()))}"
            text += '\n'
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # also for sizes of 0, a context like a stream, all threads alike, all modes alike, an output that stays, a free that
    # takes place, only one of several recordings
    for wrong in ('nothing', 'context', 'thread', 'relaxed', 'output', 'freed', 'first'):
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
