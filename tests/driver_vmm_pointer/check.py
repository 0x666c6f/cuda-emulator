# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


WIDE = {1, 3, 4, 7, 11, 12, 14, 17, 18, 19, 20}  # attributes of eight bytes, the others have four
PAGE = 2 << 20


def expected(range_is_mapping=False, hidden=True):
    """Six pages: n = page 1, no access. r = page 2, read. w = pages 3 and 4, read-write, may be exported. Pages 0 and 5 have no mapping."""
    pages = {'hole': (0, None), 'none': (1, (1, 1, 0, 0)), 'read': (2, (2, 1, 1, 0)), 'write': (4, (3, 2, 3, 1)), 'end': (5, None)}
    out = []
    for name, (page, mapping) in pages.items():
        here = f'p+{page * PAGE + 5}'
        base, size, access, handles = mapping or (0, 0, 3, 0)
        seen = mapping and (access or not hidden)
        out.append(f'{name} range ' + (f'0 p+{base * PAGE} {size * PAGE}' if seen else '500 0 0'))
        where, extent = (base, size) if range_is_mapping and mapping else (0, 6)
        value = {a: '0' for a in (1, 6, 8, 10, 15, 17, 21)}
        value.update({
            2: 2 if mapping else 0, 3: here if seen or not mapping else 0, 4: 0 if mapping else here, 7: 'id' if mapping else 0,
            9: 0 if mapping else -1, 11: f'p+{where * PAGE}', 12: extent * PAGE, 13: int(bool(mapping)), 14: handles, 16: access,
            18: size * PAGE, 19: f'p+{base * PAGE}' if mapping else 0, 20: 'id' if mapping else 0})
        for a in sorted(value):
            if not mapping:
                one = '1 kept'
            else:
                one = f'{int(a == 4 or (a == 3 and not seen))} {value[a]}'
            out.append(f'{name} {a} {one} list 0 {value[a]}')
        out.append(f'{name} sync {801 if mapping else 1}')
        out.append(f'{name} runtime ' + (f'2 0 {here if access else 0} 0' if mapping else f'0 -1 {here} {here}'))
    return '\n'.join(out + [
        'buffer inside 1 other 0 same_allocation 0 plain 0 after_remap 0',
        'block inside 1 other 0 same_allocation 1 plain 0 after_remap 1', ''])


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules'
    assert golden != expected(range_is_mapping=True), 'the range of one mapping must differ'
    assert golden != expected(hidden=False), 'an address range for a mapping without access must differ'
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
