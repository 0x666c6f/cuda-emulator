"""Functions and operators of _Float128 against a GB10. README.md says what is compared.

check.py replay|types|faults CXX OPT LIBRARY
check.py digests FILE      the lines of gb10.txt from what functions wrote there"""
import hashlib
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-ffp-contract=off', '-pthread', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}']


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=400, check=True, **more)


def build(work, source, changed=None):
    """changed: an object that stands before the library, and so takes the place of its own."""
    cxx, opt, library = sys.argv[2:]
    made = work / f'{source}.o'
    if not made.exists():
        run(cxx, *FLAGS, f'-O{opt}', '-x', 'c++', '-c', HERE / source, '-o', made)
    program = (changed or made).with_suffix('.run')
    run(cxx, '-pthread', made, *([changed] if changed else []), Path(library).resolve(), '-ldl', '-o', program)
    return program


def digests(data):
    """One line for each function: 64 bytes with its name and a length, then the bytes."""
    out, at = {}, 0
    while at < len(data):
        name, length = data[at:at + 64].rstrip(b'\0').decode().rsplit(' ', 1)
        at += 64 + int(length)
        out[name] = hashlib.sha256(data[at - int(length):at]).hexdigest()[:32]
    return out


def wrong(program):
    out = program.with_suffix('.out')
    run(program, 'all', 1, 16, out)
    data = out.read_bytes()
    out.unlink()
    got, want = digests(data), dict(x.split()[::-1] for x in (HERE / 'gb10.txt').read_text().splitlines())
    assert got.keys() == want.keys()
    return {x for x in want if got[x] != want[x]}, len(want), len(data) - 64 * len(want)


def replay(work):
    bad, count, size = wrong(build(work, 'functions.cu'))
    assert not bad, bad
    print(f'{count} functions, {size} bytes, as on a GB10')


def types(work):
    print(run(build(work, 'types.cu'), stdout=subprocess.PIPE, text=True).stdout, end='')


FAULTS = {  # a change of emu/device_fp128.cpp, and functions that must show it
    'a sum of two that leaves its error out': ('Three normal(Three x) {\n  x = ordered(x);', 'Three normal(Three x) {\n  x = ordered({x.a, x.b, 0});', {'sin', 'exp', 'log2', 'pow'}),
    'one coefficient a last place off': ('0x1.921fb54442d18p0, 0x1.1a62633145c07p-54,', '0x1.921fb54442d18p0, 0x1.1a62633145c08p-54,', {'asin', 'acos', 'atan'}),
    '45 bits of 1 / (2 pi) a place too low': ('45 * i - 7;', '45 * i - 6;', {'sin', 'cos', 'tan'}),
    'the way that ties go': ('(0x1p-97 + 0x1p-60)', '(0x1p-97 + 0x1.00001p-60)', {'pow'}),
    'the smaller of two NaNs': ('(a > b ||', '(a < b ||', {'add', 'sub', 'div', 'fma'}),
    'what a sum loses below its last place': ('s.low |= lost != 0;', '', {'fma'}),
    'halves away from zero': ('(rest == unit >> 1 && (e ? (low & unit) != 0 : true))', 'rest == unit >> 1', {'rint'}),
    'a reciprocal that is not below its number': ('per.t = {cleared(toward_zero(per.t.a), 8), 0, 0};', 'per.t = {cleared(per.t.a, 8) * (1 + 0x1p-44), 0, 0};', {'fmod'}),
}


def faults(work):
    text = (ROOT / 'emu/device_fp128.cpp').read_text()
    build(work, 'functions.cu')

    def shows(item):
        i, (old, new, must) = item
        assert text.count(old) == 1, old
        folder = work / f'fault{i}'
        folder.mkdir()
        (folder / 'changed.cpp').write_text(text.replace(old, new))
        run(sys.argv[2], *FLAGS, '-O1', '-c', folder / 'changed.cpp', '-o', folder / 'changed.o')
        bad = wrong(build(work, 'functions.cu', folder / 'changed.o'))[0]
        return must - bad, bad
    with ThreadPoolExecutor(3) as pool:
        for what, (missing, bad) in zip(FAULTS, pool.map(shows, enumerate(FAULTS.values()))):
            assert not missing, (what, missing)
            print(f'{what}: shows in {len(bad)} functions')


if __name__ == '__main__':
    if sys.argv[1] == 'digests':
        print('\n'.join(f'{value} {name}' for name, value in digests(Path(sys.argv[2]).read_bytes()).items()))
    else:
        with tempfile.TemporaryDirectory(prefix='math128-') as folder:
            {'replay': replay, 'types': types, 'faults': faults}[sys.argv[1]](Path(folder))
