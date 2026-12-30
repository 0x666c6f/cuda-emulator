# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 precision conversions, native calls and the narrowing boundary."""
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
    subprocess.run(cmd, check=True, cwd=work, timeout=160)


def build(work, flags, library, name):
    exe = work / name
    if name == 'oracle':
        run(work, flags[0], '-std=c++17', '-O2', HERE / 'oracle.cpp', '-o', exe)
        return
    original = work / (name + '.raw.ii')
    translated = work / (name + '.lowered.ii')
    report = work / (name + '.json')
    source = 'convert' if name == 'wrong' else name
    run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', '-I', work,
        HERE / (source + '.cu'), '-o', original)
    if name == 'wrong':
        text = original.read_text()
        # Seed two independent errors in the real PTX before translation.
        for op, fault in [('cvt.rmi.s32.f64', 'cvt.rpi.s32.f64'), ('cvt.ftz.f64.f32', 'cvt.f64.f32')]:
            need(text.count(op + ' ') == 1, 'cannot introduce ' + op + ' fault')
            text = text.replace(op + ' ', fault + ' ')
        original.write_text(text)
    strict = [] if name == 'negative' else ['--strict']
    run(work, sys.executable, '-IB', TOOL, original, '-o', translated, '--report', report, *strict)
    if name == 'convert':
        rows = json.loads(report.read_text())
        allow = dict(runpy.run_path(str(TOOL))['conversions']())
        need(len(allow) == 236 and rows['lowered'] == dict.fromkeys(allow, 1) and not rows['refused'], rows)
    run(work, *flags, translated, library, '-o', exe)


def check(work, *names):
    for stem in names:
        for suffix in ('.in', '.out'):
            file = stem + suffix
            need(sha(work / file) == GOLD['sha256'][file], 'GB10 mismatch in ' + file)
        print(stem, (work / (stem + '.out')).stat().st_size, 'output bytes match')


def native(work, width, columns):
    # Project the checked output onto 36 CUDA calls in the native binary.
    # This never uses the native implementation on the host as an oracle.
    digest = hashlib.sha256()
    pick = operator.itemgetter(*columns)
    pack = struct.Struct('<64I').pack
    rows = struct.Struct(f'<{width}I')
    with (work / 'convert.out').open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * rows.size), b''):
            for row in rows.iter_unpack(chunk):
                digest.update(pack(*pick(row)))
    need(GOLD['sha256']['native.in'] == GOLD['sha256']['convert.in'], 'different inputs')
    need(digest.hexdigest() == GOLD['sha256']['native.out'], 'native CUDA columns disagree')
    print('all 16,777,216 native CUDA words match')


def faults(work, offsets, width):
    correct = work / 'good.out'
    actual = work / 'convert.out'
    actual.rename(correct)
    run(work, work / 'wrong')
    need(sha(work / 'convert.in') == GOLD['sha256']['convert.in'], 'fault changed inputs')
    observed = sha(actual)
    need(observed != GOLD['sha256']['convert.out'], 'missed wrong instructions')
    a, b = offsets['cvt.rmi.s32.f64'], offsets['cvt.rpi.s32.f64']
    c, d = offsets['cvt.ftz.f64.f32'], offsets['cvt.f64.f32']
    rn = flush = 0
    with correct.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as data:
        with memoryview(data).cast('I') as bits:
            for i in range(0, len(bits), width):
                rn += bits[i+a] != bits[i+b]
                flush += bits[i+c] != bits[i+d] or bits[i+c+1] != bits[i+d+1]
                bits[i+a] = bits[i+b]
                bits[i+c], bits[i+c+1] = bits[i+d], bits[i+d+1]
        need(hashlib.sha256(data).hexdigest() == observed, 'unexpected fault pattern')
    need(rn and flush, 'both faults must be visible')
    print(rn, 'rounding decisions and', flush, 'FTZ decisions detected')


def negatives(work):
    run(work, work / 'negative', 'local')
    for key, op in [('mode', 'cvt.rna.f32.f64'), ('int', 'cvt.rn.s32.f64'), ('tofp', 'cvt.rpi.f32.s32'),
                    ('wide', 'cvt.rp.f64.f32'), ('ftz', 'cvt.rmi.ftz.u32.f64'), ('order', 'cvt.rz.sat.ftz.f32.f64'),
                    ('type', 'cvt.rn.f32.f64'), ('out', 'cvt.rzi.u32.f32'), ('arity', 'cvt.rni.s32.f32')]:
        p = subprocess.run([work / 'negative', key], cwd=work, timeout=10, capture_output=True)
        need(p.returncode == -signal.SIGABRT and ('unsupported PTX ' + op).encode() in p.stderr,
             (key, p.returncode, p.stderr))
    print('local FP64 register and nine named rejections checked')


def main():
    cxx, lib, opt, *extra = sys.argv[1:]
    need(extra in ([], ['--full']), 'optional --full checks every input in the last gap')
    flags = [cxx, *FLAGS, '-O' + opt]
    library = Path(lib).resolve()
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='inline-ptx-convert-') as tmp:
        work = Path(tmp)
        offsets, width, columns = runpy.run_path(str(HERE / 'generate.py'))['generate'](work)
        for file, digest in GOLD['source'].items():
            path = HERE / file if file.endswith(('.cu', '.py')) else work / file
            need(sha(path) == digest, f'{file} changed, repeat the hardware capture')
        with ThreadPoolExecutor(max_workers=2) as pool:
            names = ('convert', 'wrong', 'edge', 'sweep', 'oracle', 'negative')
            jobs = {k: pool.submit(build, work, flags, library, k) for k in names}
            jobs['convert'].result()
            run(work, work / 'convert')
            check(work, 'convert')
            native(work, width, columns)
            jobs['wrong'].result()
            faults(work, offsets, width)
            jobs['edge'].result()
            run(work, work / 'edge')
            check(work, 'expand', 'contract')
            jobs['sweep'].result()
            run(work, work / 'sweep', *extra)
            check(work, 'sweep')
            jobs['oracle'].result()
            run(work, work / 'oracle')
            jobs['negative'].result()
            negatives(work)


if __name__ == '__main__':
    main()
