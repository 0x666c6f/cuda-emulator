# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


COPIES = 'copy2d copy2d_host copy3d copy'.split()
SETS = 'set2d_8 set2d_16 set2d_32 set2d_one_row set3d set3d_flat'.split()
REFUSED = ('peer peer_size0 peer_null peer_no_context peer3d rt_peer rt_peer3d prefetch prefetch_size0 prefetch_null prefetch_device7 '
           'rt_prefetch rt_prefetch_size0 prefetch_batch prefetch_batch_device_memory prefetch_batch_empty prefetch_batch_no_location '
           'rt_prefetch_batch discard discard_null rt_discard discard_prefetch rt_discard_prefetch').split()
WRONG = ('copy2d_pitch copy2d_null set2d_width set2d_pitch0 set2d_16_odd set3d_width write_odd write_flag prefetch_flags rt_prefetch_flags '
         'prefetch_batch_flags').split()
NOTHING = 'copy2d_width0 set2d_width0 set3d_width0'.split()


def line(name, rc=0, nodes='', late='00', launch=0, ends=False):
    if ends:
        return f'{name} rc 900 status 2 next 901 end 901 early 00'
    return f'{name} rc {rc} status 1 next 0 end 0 early 00 nodes{nodes} launch {launch} late {late}'


def expected(runs_at_once=False, refusals_end=True, merged_layers=False):
    rows = [line(n, nodes=' 1', late='90' if n != 'copy2d_host' else '70') for n in COPIES]
    rows += [line(n, nodes=' 2', late='70') for n in SETS]
    rows.append(line('set3d_gap', nodes=' 2' if merged_layers else ' 2 2', late='?0'))
    rows += [line(n, nodes=' 12', late='?0') for n in ('write32', 'write64')]
    rows += [line(n, nodes=' 12') for n in ('wait32', 'wait64')]
    rows.append(line('write_null', nodes=' 12', launch=1))
    rows += [line(n, nodes=' 10') for n in ('pool', 'rt_pool')]
    rows += [line(n, rc=900, ends=refusals_end) for n in REFUSED]
    rows.append(line('rt_peer_device7', rc=101))
    rows += [line(n, rc=1) for n in WRONG]
    rows += [line(n) for n in NOTHING]
    text = '\n'.join(rows) + '\n'
    return text.replace('early 00 nodes 1 ', 'early 70 nodes ') if runs_at_once else text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules'
    assert golden != expected(runs_at_once=True), 'copies that run while the stream records must differ'
    assert golden != expected(refusals_end=False), 'a refusal that lets the capture go on must differ'
    assert golden != expected(merged_layers=True), 'one node for layers with a gap must differ'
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
