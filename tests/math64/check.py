"""The <math.h> functions of double against a GB10. README.md says what is compared.

check.py replay|names|faults CXX OPT LIBRARY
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


def names(work):
    for name, what in ('names', 'calls, as with nvcc'), ('classes', 'lines of classes, signs and nan(), as on a GB10'):
        got = run(build(work, f'{name}.cu'), stdout=subprocess.PIPE, text=True).stdout
        assert got == (HERE / f'{name}.txt').read_text(), got
        print(len(got.splitlines()), what)


FAULTS = {  # a change of emu/device_math64.cpp, and functions that must show it
    'a product and a sum, rounded apart': ('v = fma(v, x, c[i]);', 'v = add(mul(v, x), c[i]);', {'sin', 'exp', 'erf', 'tgamma', 'j0', 'atan2'}),
    'one step less to a reciprocal': ('return fma(fma(e, e, e), r, r);', 'return fma(e, r, r);', {'log', 'atan', 'erfc', 'cbrt', 'lgamma'}),
    'one word less of 2/pi': ('19 - from : 18', '18 - from : 18', {'sin', 'cos', 'tan', 'sincos', 'j1'}),
    'the low part of a power left out': ('fma(r, add(b, sub(a, s)), r)', 'r', {'pow'}),
    'a square root without its last step': ('return fma(fma(e, .375, .5), mul(e, r), r);', 'return fma(mul(e, r), .5, r);', {'hypot', 'norm4d', 'rnorm3d', 'cyl_bessel_i0'}),
    'a half away from zero': ('return is_nan(a) ? add(a, a) : __builtin_rint(a);', 'return is_nan(a) ? add(a, a) : __builtin_round(a);', {'rint', 'nearbyint'}),
}


def faults(work):
    text = (ROOT / 'emu/device_math64.cpp').read_text()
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
        with tempfile.TemporaryDirectory(prefix='math64-') as folder:
            {'replay': replay, 'names': names, 'faults': faults}[sys.argv[1]](Path(folder))
