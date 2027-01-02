# SPDX-License-Identifier: Apache-2.0
"""PTX integer constant expressions (PTX ISA 9.5, 4.5.1 and 4.6) in the selectors of mma.sp and block-scaled mma.sync, against
a GB10 and ptxas 13.5. README.md says what each part holds.

check.py values|statements|products|faults CXX LIBRARY"""
import collections
import json
import re
import resource
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-O1', '-w', '-pthread', '-ffp-contract=off', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
         f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}', '-include', 'nvcc.h', '-include', 'ptx_traps.h']
SP16 = 'mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6,%7}, {%8,%9,%10,%11}, %12, '
FAULTS = {  # changes of tools/inline_ptx.py, and the part that must then fail
    'octal read as decimal': ("else 8 if digits.startswith('0') and len(digits) > 1 else 10", 'else 10', 'values'),
    'literals past .s64 stay signed': ("m[1].endswith('U') or value >= 2 ** 63", "m[1].endswith('U')", 'values'),
    'shift by the whole count': ('u, n = ua, b % 64', 'u, n = ua, min(b, 64)', 'values'),
    '% with sign': ('                    a = a % b\n', '                    a = (signed(a) % signed(b)) & mask\n', 'values'),
    'selector read as 0': ("        return f'{value}u'\n", "        return '0u'\n", 'products'),
}


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=900, **more)


def tool(path=ROOT / 'tools/inline_ptx.py'):
    return runpy.run_path(str(path))


def values(_, path=ROOT / 'tools/inline_ptx.py'):
    """The evaluator gives the 64 bits that a GB10 stored for each of the 565 expressions (gpuq 2864)"""
    constant = tool(path)['constant']
    lines = (HERE / 'gb10_values.txt').read_text().splitlines()
    assert lines[0] == 'error 0'
    wrong = [e for h, e in (l.split(' ', 1) for l in lines[1:]) if constant(e) != int(h, 16)]
    if path != ROOT / 'tools/inline_ptx.py':
        return wrong
    assert not wrong, wrong[:10]
    print(f'{len(lines) - 1} expressions: each value as a GB10 has it')


def statements(_):
    """What ptxas takes and refuses, in mov.b64 (the evaluator) and as a selector of mma.sp (the translator)"""
    t = tool()
    rows = [(l[0], l[2:].split('  # ')[0]) for l in (HERE / 'ptxas.txt').read_text().splitlines()]
    wrong = [e for mark, e in rows if (t['constant'](e) is not None) != (mark == '+')]
    assert not wrong, wrong
    taken = 0
    for mark, e in rows:
        text = SP16 + e.replace('%', '%%') + ';'
        source = (f'{t["START"]}\nvoid f() {{ float d0, d1, d2, d3; unsigned a0 = 0, a1 = 0, b0 = 0, b1 = 0, e = 0; float c0 = 0, c1 = 0, c2 = 0, c3 = 0; '
                  f'{t["MARKER"]} volatile({json.dumps(text)} : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) : "r"(a0), "r"(a1), "r"(b0), "r"(b1), '
                  f'"f"(c0), "f"(c1), "f"(c2), "f"(c3), "r"(e)); }}\n')
        try:
            t['translate'](source, True)
            ok = True
        except t['Refuse']:
            ok = False
        value = t['constant'](e)
        # taken: what ptxas takes, in 32 bits, without white space (an operand of the translator has none)
        assert ok == (mark == '+' and value is not None and value < 2 ** 32 and not re.search(r'\s', e)), (e, ok)
        taken += ok
    print(f'{len(rows)} expressions: {sum(m == "+" for m, _ in rows)} taken by ptxas, the same by the evaluator; {taken} taken as a selector, the others refused')


def build(work, name='products', path=ROOT / 'tools/inline_ptx.py'):
    raw, low, out = work / f'{name}.raw.ii', work / f'{name}.ii', work / name
    run(sys.argv[2], *FLAGS, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / 'products.cu', '-o', raw, check=True)
    run(sys.executable, '-IB', path, raw, '-o', low, '--strict', check=True)
    run(sys.argv[2], *FLAGS[:-4], '-x', 'c++', low, '-x', 'none', Path(sys.argv[3]).resolve(), '-o', out, check=True)
    return out


def products(work, path=ROOT / 'tools/inline_ptx.py', name='products'):
    """The 406 products with selectors as expressions give the digests of a GB10; on the GB10 the spellings of one value agree and values differ"""
    gb10 = (HERE / 'gb10_products.txt').read_text()
    groups = collections.defaultdict(set)
    for line in gb10.splitlines():
        label, rest = line.rsplit(': ', 1)
        words = label.split()
        assert rest.split()[0] == '0', line
        groups[tuple(words[:-1])].add(rest.split()[1])
    assert all(len(g) == 1 for g in groups.values()), 'a GB10 gives one digest for each value'
    by_field = collections.defaultdict(list)
    for key, g in groups.items():
        by_field[key[:-1]].append(*g)
    assert all(len(set(v)) == len(v) for v in by_field.values()), 'each value of a selector changes the product'
    got = run(build(work, name, path), stdout=subprocess.PIPE, text=True).stdout
    if path != ROOT / 'tools/inline_ptx.py':
        return [a for a, b in zip(gb10.splitlines(), got.splitlines()) if a != b] or got != gb10
    assert got == gb10, [x for x in zip(gb10.splitlines(), got.splitlines()) if x[0] != x[1]][:5]
    print(f'{len(gb10.splitlines())} products as on the GB10: {len(groups)} selector values of {len(by_field)} selectors, each in several spellings')


def faults(work):
    source = (ROOT / 'tools/inline_ptx.py').read_text()
    for i, (what, (old, new, part)) in enumerate(FAULTS.items()):
        assert source.count(old) == 1, what
        path = work / f'inline_ptx{i}.py'
        path.write_text(source.replace(old, new))
        wrong = values(work, path) if part == 'values' else products(work, path, f'fault{i}')
        assert wrong, what
        print(f'{what}: {part} fail' + (f' ({len(wrong)} expressions)' if part == 'values' else ''))


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix='ptx-constants-') as folder:
        {'values': values, 'statements': statements, 'products': products, 'faults': faults}[sys.argv[1]](Path(folder))
