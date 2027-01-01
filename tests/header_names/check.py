"""The toolkit's small headers by their names, against a GB10. README.md says what is compared.

check.py replay|alone|faults CXX OPT LIBRARY"""
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE, WANT = HERE / 'uses.cu', (HERE / 'gb10.txt').read_text()


def compiler(emu=ROOT / 'emu', *first):
    return [sys.argv[2], '-std=c++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-ffp-contract=off', '-pthread', f'-I{emu}', f'-I{emu / "include"}', '-include', 'nvcc.h', *first, f'-O{sys.argv[3]}', '-x', 'c++', str(SOURCE)]


def different(program, emu=ROOT / 'emu', *first):
    """The lines that are not those of a GB10."""
    subprocess.run([*compiler(emu, *first), '-x', 'none', str(Path(sys.argv[4]).resolve()), '-ldl', '-o', str(program)], check=True, timeout=400)
    got = subprocess.run([str(program)], check=True, timeout=100, stdout=subprocess.PIPE, text=True).stdout.splitlines()
    want = WANT.splitlines()
    assert len(got) == len(want)
    return [(i + 1, a, b) for i, (a, b) in enumerate(zip(want, got)) if a != b]


def replay(work):
    for first in (), ('-include', 'device_math.h'):  # also with the mathematical functions of a GB10 for the whole file
        bad = different(work / 'uses', ROOT / 'emu', *first)
        assert not bad, (first, bad[:5])
    print(f'{len(WANT.splitlines())} lines, as on a GB10')


def alone(work):
    """Each header as the only one, with its use."""
    headers = re.findall(r'^#if ON\((\d+)\)\n#include <(.+)>', SOURCE.read_text(), re.M)

    def compiles(item):
        done = subprocess.run([*compiler(), f'-DPROBE={item[0]}', '-fsyntax-only', '-Wall', '-Wno-unused', '-Werror'], timeout=400, stderr=subprocess.PIPE, text=True)
        return item[1], done.returncode, done.stderr[:1500]
    with ThreadPoolExecutor(3) as pool:
        for name, code, words in pool.map(compiles, headers):
            assert not code, (name, words)
    print(f'{len(headers)} headers, each alone')


FAULTS = {  # a change of a file under emu/, and the lines that must show it
    'a NaN taken before a number': ('device_common.h', 'return a == a ? a : b == b ? b :', 'return a != a ? a : b != b ? b :', 300),
    'an int that keeps its sign': ('device_common.h', 'return (R)a < (R)b ? (R)a : (R)b; }', 'return (long long)a < (long long)b ? (R)a : (R)b; }', 27),
    'zeros without an order': ('device_common.h', '(__builtin_signbit(a) != 0) != larger ? a : b', 'true ? a : b', 40),
    'a constant with a digit less': ('include/math_constants.h', '0.7853982f', '0.785398f', 10),
    'the value of an element type': ('include/library_types.h', 'CUDA_R_8F_E5M2 = 29', 'CUDA_R_8F_E5M2 = 30', 470),
}


def faults(work):
    def shows(item):
        i, (path, old, new, line) = item
        emu = work / f'emu{i}'
        shutil.copytree(ROOT / 'emu', emu)
        text = (emu / path).read_text()
        assert text.count(old) == 1, old
        (emu / path).write_text(text.replace(old, new))
        lines = [x[0] for x in different(work / f'fault{i}', emu)]
        return line, lines
    with ThreadPoolExecutor(3) as pool:
        for what, (line, lines) in zip(FAULTS, pool.map(shows, enumerate(FAULTS.values()))):
            assert line in lines, (what, line, lines)
            print(f'{what}: shows in {len(lines)} lines')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='header-names-') as folder:
        {'replay': replay, 'alone': alone, 'faults': faults}[sys.argv[1]](Path(folder))
