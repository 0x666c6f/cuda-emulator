# SPDX-License-Identifier: Apache-2.0
"""Replay explicit arithmetic, two NaN contexts and every first-binade mantissa."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import mmap
import operator
from pathlib import Path
import resource
import runpy
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLD = json.loads((HERE / 'gb10.json').read_text())
TOOL = ROOT / 'tools' / 'inline_ptx.py'
FLAGS = ['-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-ffp-contract=off',
         '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']


def need(ok, message):
    if not ok:
        sys.exit(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1048576), b''):
            digest.update(part)
    return digest.hexdigest()


def run(work, *cmd):
    subprocess.run(cmd, check=True, cwd=work, timeout=300)


def build(work, flags, library, name):
    exe = work / name
    if name == 'oracle':
        run(work, flags[0], '-std=c++17', '-O2', HERE / 'oracle.cpp', '-o', exe)
        return
    original = work / (name + '.raw.ii')
    translated = work / (name + '.lowered.ii')
    report = work / (name + '.json')
    source = 'arithmetic' if name in ('wrong', 'quotient') else name
    extra = ['-DQUOTIENT'] if name == 'quotient' else []
    run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', '-I', work, *extra,
        HERE / (source + '.cu'), '-o', original)
    if name == 'wrong':
        text = original.read_text()
        # Split an FMA at a rounded product and introduce two unrelated errors.
        for op, fault in [('fma.rn.f32 %0,%1,%2,%3;',
                           '{ .reg .f32 p; mul.rn.f32 p,%1,%2; add.rn.f32 %0,p,%3; }'),
                          ('mul.rp.f64 ', 'mul.rm.f64 '), ('add.rn.sat.f32 ', 'add.rn.f32 ')]:
            need(text.count(op) == 1, 'cannot introduce ' + op + ' fault')
            text = text.replace(op, fault)
        original.write_text(text)
    strict = [] if name == 'negative' else ['--strict']
    run(work, sys.executable, '-IB', TOOL, original, '-o', translated, '--report', report, *strict)
    if name == 'arithmetic':
        rows = json.loads(report.read_text())
        allow = runpy.run_path(str(TOOL))['ARITHMETIC']
        need(len(allow) == 168 and rows['lowered'] == dict.fromkeys(allow, 1) and not rows['refused'], rows)
    run(work, *flags, translated, library, '-o', exe)


def check(work, name, *args):
    run(work, work / name, *args)
    stem = name + ({'--collision': '-nan', '--equal': '-same'}[args[0]] if args else '')
    for suffix in ('.in', '.out'):
        file = stem + suffix
        need(sha(work / file) == GOLD['sha256'][file], 'GB10 mismatch in ' + file)
    print(stem, (work / (stem + '.out')).stat().st_size, 'output bytes match')


def projections(work, offsets, width, legacy, suffix):
    # Three additional GB10 binaries used volatile loads, ordinary loads,
    # or the CUDA C++ calls. Compare all unambiguous outputs bit for bit.
    cols = list(legacy)
    for k, mode in enumerate(('rn', 'rz', 'rm', 'rp')):
        j = offsets['mad.' + mode + '.f64']
        cols[k * 10 + 8:k * 10 + 8] = [j, j + 1]
    pick = operator.itemgetter(*cols)
    native = operator.itemgetter(*legacy)
    pack = struct.Struct('<40I').pack
    reduced = struct.Struct('<32I').pack
    combo, lib = hashlib.sha256(), hashlib.sha256()
    rows = struct.Struct(f'<{width}I')
    with (work / ('arithmetic' + suffix + '.out')).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * rows.size), b''):
            for row in rows.iter_unpack(chunk):
                combo.update(pack(*pick(row)))
                lib.update(reduced(*native(row)))
    gold = GOLD['sha256']
    for name in ('ordered', 'plain', 'native'):
        need(gold[name + suffix + '.in'] == gold['arithmetic' + suffix + '.in'], 'different inputs')
        digest = lib if name == 'native' else combo
        need(digest.hexdigest() == gold[name + suffix + '.out'], 'GB10 projection mismatch ' + name)
    need(gold['plain-nan.in'] == gold['ordered-nan.in'] and gold['plain-nan.out'] != gold['ordered-nan.out'],
         'missing ambiguous device case')
    print('both instruction layouts and 16 native CUDA projections match', suffix)


def faults(work, offsets, width):
    correct = work / 'good.out'
    actual = work / 'arithmetic.out'
    actual.rename(correct)
    run(work, work / 'wrong')
    need(sha(work / 'arithmetic.in') == GOLD['sha256']['arithmetic.in'], 'fault changed inputs')
    observed = sha(actual)
    need(observed != GOLD['sha256']['arithmetic.out'], 'missed wrong instructions')
    a, b = offsets['mul.rp.f64'], offsets['mul.rm.f64']
    c, d = offsets['add.rn.sat.f32'], offsets['add.rn.f32']
    e = offsets['fma.rn.f32']
    rounding = saturation = fusion = 0
    with correct.open('rb') as f, actual.open('rb') as g:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as data, mmap.mmap(g.fileno(), 0, access=mmap.ACCESS_READ) as wrong:
            with memoryview(data).cast('I') as bits, memoryview(wrong).cast('I') as other:
                for i in range(0, len(bits), width):
                    rounding += bits[i+a] != bits[i+b] or bits[i+a+1] != bits[i+b+1]
                    saturation += bits[i+c] != bits[i+d]
                    fusion += bits[i+e] != other[i+e]
                    bits[i+a], bits[i+a+1] = bits[i+b], bits[i+b+1]
                    bits[i+c], bits[i+e] = bits[i+d], other[i+e]
            need(hashlib.sha256(data).hexdigest() == observed, 'unexpected fault pattern')
    need(rounding and saturation and fusion, 'all three faults must be visible')
    print(rounding, 'rounding,', saturation, 'saturation and', fusion, 'fusion differences detected')


def negatives(work):
    run(work, work / 'negative', 'mixed')
    ambiguous = dict(add='add.rn', sub='sub.rm', mul='mul.rz', fma='fma.rp', mad='mad.rn', sign='mul.rp')
    bad = dict(contract='mul.f32', order='add.rn.sat.ftz.f32', wide='fma.rn.ftz.f64', round='div.rna.f64',
               sat='sqrt.rn.sat.f32', arity='mad.rm.f32', pack='add.rp.f32x2', type='sub.rz.f64')
    for key in [*ambiguous, *bad]:
        p = subprocess.run([work / 'negative', key], cwd=work, timeout=10, capture_output=True)
        text = (ambiguous[key] + '.f64: ambiguous NaN payloads' if key in ambiguous
                else 'unsupported PTX ' + bad[key])
        need(p.returncode == -signal.SIGABRT and text.encode() in p.stderr, (key, p.returncode, p.stderr))
    print('six NaN conflicts and eight unsupported forms rejected by instruction name')


def main():
    cxx, lib, opt = sys.argv[1:]
    flags = [cxx, *FLAGS, '-O' + opt]
    library = Path(lib).resolve()
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='inline-ptx-arithmetic-') as tmp:
        work = Path(tmp)
        offsets, width, columns = runpy.run_path(str(HERE / 'generate.py'))['generate'](work)
        for file, digest in GOLD['source'].items():
            path = HERE / file if file.endswith(('.cu', '.py')) else work / file
            need(sha(path) == digest, f'{file} changed, repeat the hardware capture')
        with ThreadPoolExecutor(max_workers=2) as pool:
            names = ('arithmetic', 'negative', 'wrong', 'quotient', 'gap', 'oracle')
            jobs = {k: pool.submit(build, work, flags, library, k) for k in names}
            jobs['negative'].result()
            negatives(work)
            jobs['arithmetic'].result()
            check(work, 'arithmetic')
            projections(work, offsets, width, columns, '')
            jobs['wrong'].result()
            faults(work, offsets, width)
            check(work, 'arithmetic', '--equal')
            projections(work, offsets, width, columns, '-same')
            jobs['quotient'].result()
            check(work, 'quotient', '--collision')
            jobs['gap'].result()
            check(work, 'gap')
            jobs['oracle'].result()
            run(work, work / 'oracle')


if __name__ == '__main__':
    main()
