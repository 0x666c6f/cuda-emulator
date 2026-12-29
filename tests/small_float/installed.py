# SPDX-License-Identifier: Apache-2.0
"""Compile each CUDA 13.5 include order in isolation against a fresh installation."""
from collections import Counter
import csv
from itertools import permutations
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def matrix():
    with Path(__file__).with_name('includes.csv').open(newline='') as stream:
        header, *rows = csv.reader(stream)
    orders = header[2:]
    expected = {''.join(p) for size in (1, 2, 3) for p in permutations('468', size)}
    if len(orders) != 15 or set(orders) != expected:
        raise ValueError('incomplete include orders')
    if len(rows) != 56 or any(len(row) != len(header) for row in rows):
        raise ValueError('incomplete CUDA signature table')
    counts = Counter(cell for row in rows for cell in row[2:])
    if len({row[0] for row in rows}) != 56 or counts != {'X': 780, '-': 60}:
        raise ValueError('invalid CUDA visibility matrix')
    return {order: [(row[0], row[1], row[i]) for row in rows]
            for i, order in enumerate(orders, 2)}


def probe(cxx, root, order, rows):
    lines = [f'#include <cuda_fp{k}.h>' for k in order]
    lines.append('#include <type_traits>')
    for name, signature, visibility in rows[order]:
        lines.extend([f'#ifdef {name}', f'#error macro in place of {name}', '#endif'])
        if visibility == 'X':
            lines.append(f'static_assert(std::is_same_v<decltype(::{name}), {signature}>, "{name}");')
        else:
            # This declaration conflicts with any function of that name.
            # An unrelated compiler error cannot count as proof of absence.
            lines.append(f'constexpr int {name} = 0;')
    if order == '468':
        # A wrong alias can change both sides of a function type check.
        for k in '468':
            pair = 'unsigned char' if k == '4' else 'unsigned short'
            lines.append(f'static_assert(std::is_same_v<__nv_fp{k}_storage_t, unsigned char>);')
            lines.append(f'static_assert(std::is_same_v<__nv_fp{k}x2_storage_t, {pair}>);')
    return subprocess.run([cxx, '-std=c++17', '-fsyntax-only', '-fmax-errors=1',
                           '-I', root, '-I', root / 'include', '-x', 'c++', '-'],
                          input='\n'.join(lines) + '\n', capture_output=True, text=True)


def check(cxx, root, rows):
    for k in '468':
        if not (root / 'include' / f'cuda_fp{k}.h').is_file():
            raise SystemExit(f'cuda_fp{k}.h missing from installation')
    errors = []
    for order in rows:
        result = probe(cxx, root, order, rows)
        if result.returncode:
            errors.append(f'include order {order}\n{result.stderr}')
    if errors:
        raise SystemExit('\n'.join(errors))
    print('15 include orders, 780 exact signatures, 60 expected absences')


def controls(cxx, root, rows):
    # Change only the disposable installation. Require the intended diagnostic.

    def reject(k, old, new, order, name, reason):
        path = root / 'include' / f'cuda_fp{k}.h'
        original = path.read_text()
        if original.count(old) != 1:
            raise ValueError(f'cannot inject fault in {path.name}')
        path.write_text(original.replace(old, new))
        try:
            result = probe(cxx, root, order, rows)
            if result.returncode != 1 or name not in result.stderr or reason not in result.stderr:
                raise SystemExit(f'failed control for {name}\n{result.stderr}')
        finally:
            path.write_text(original)
        print(f'control rejected in order {order} for {name}')

    reject('4', '#include "cuda_fp6.h"', '#include "../small_float.h"',
           '4', '__nv_cvt_double_to_fp6', 'has not been declared')
    reject('8', '__nv_cvt_float_to_fp8(float x,', '__nv_cvt_float_to_fp8(const float& x,',
           '8', '__nv_cvt_float_to_fp8', 'static assertion failed')
    reject('8', '#include "../small_float.h"', '#include "../small_float.h"\nint __nv_cvt_double_to_fp4();',
           '8', '__nv_cvt_double_to_fp4', 'redeclared')


if __name__ == '__main__':
    cxx, cmake, build, includedir, config = sys.argv[1:]
    for key in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        os.environ.pop(key, None)
    os.environ['LC_ALL'] = 'C'
    with tempfile.TemporaryDirectory() as work:
        # Stage absolute install destinations under the temporary root too.
        subprocess.run([cmake, '--install', build, '--prefix', '/package'] +
                       (['--config', config] if config else []),
                       check=True, env=dict(os.environ, DESTDIR=work))
        headers = Path(work) / (Path('/package') / includedir).relative_to('/')
        headers = headers.resolve()
        if Path(work).resolve() not in headers.parents:
            raise SystemExit('expected a temporary package installation')
        rows = matrix()
        check(cxx, headers, rows)
        controls(cxx, headers, rows)
