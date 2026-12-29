# SPDX-License-Identifier: Apache-2.0
"""Reproduce the global memory instruction corpus without CUDA or a device."""
import collections
import hashlib
import json
from pathlib import Path
import resource
import runpy
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLD = json.loads((HERE / 'gb10.json').read_text())
TOOL = [sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py']
FLAGS = ['-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-ffp-contract=off',
         '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
GEN = runpy.run_path(str(HERE / 'generate.py'))
CASES = list(GEN['variants']())


def need(ok, message):
    if not ok:
        sys.exit(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(work, *cmd):
    subprocess.run(cmd, check=True, cwd=work, timeout=100)


def build(work, source, flags, library):
    original, translated = work / 'raw.ii', work / 'lowered.ii'
    exe, report = work / 'test', work / 'ops.json'
    run(work, *flags, '-x', 'c++', '-E', '-P', '-I', work, '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / source, '-o', original)
    strict = ['--strict'] if source == 'cache.cu' else []
    run(work, *TOOL, original, '-o', translated, '--report', report, *strict)
    run(work, *flags, translated, library, '-o', exe)
    return exe, json.loads(report.read_text())


def controls(work, flags, library):
    exe, report = build(work, 'controls.cu', flags, library)
    run(work, exe, 'order')
    run(work, exe, 'edges')
    errors = {
        'empty': 'null or misaligned', 'misaligned': 'null or misaligned',
        'first': 'read-only weights', 'last': 'read-only weights',
        'weights': 'read-only weights', 'overlap': 'read-only weights',
        'nc': 'an __ldg of what is no weight', 'shared': 'st.global: shared',
        'wrong-space': 'ld.global: shared', 'wide': 'ld.global.ca.v4.u64',
        'bad-load': 'ld.global.wt.s32', 'bad-store': 'st.global.ca.b32',
        'tail': 'st.global.cg.b128', 'float': 'expected f32 data register',
        'size': 'expected f64 data register', 'narrow': 'expected u32 data register',
        'mixed': 'expected initialized r', 'duplicate': 'duplicate vector destination',
        'shape': 'expected 4 vector elements', 'address': 'expected initialized l',
        'suffix': 'ld.global.ca.s8.extra',
    }
    need(sum(report['refused'].values()) == 12, report)
    for mode, reason in errors.items():
        p = subprocess.run([exe, mode], cwd=work, timeout=15, capture_output=True)
        need(p.returncode == -signal.SIGABRT and reason.encode() in p.stderr, (mode, p.returncode, p.stderr))
    print(len(errors), 'address, shape and opcode refusals caught')


def faults(work, flags, library):
    # Change PTX in the input, not a byte in the answer. Require the exact
    # corruptions at the two affected outputs and no others.
    path = work / 'raw.inc'
    source = path.read_text()
    changes = [('ld.global.ca.s8 %0', 'ld.global.ca.u8 %0'),
               ('st.global.wt.v4.u32 [%4],{%0,%1,%2,%3}', 'st.global.wt.v4.u32 [%4],{%3,%2,%1,%0}')]
    for old, new in changes:
        need(old in source, old)
        source = source.replace(old, new, 1)
    path.write_text(source)
    expected = bytearray((work / 'cache.out').read_bytes())
    # For each case the test driver rotates all 2048 source rows.
    stride = 48
    for op, (old, _) in enumerate(changes):
        case = next(i for i, (_, _, name, _) in enumerate(CASES) if name == old.split()[0])
        count = 0
        for row in range(2048):
            pos = (case * 2048 + row) * stride
            if op == 0:
                if expected[pos] >= 128:
                    expected[pos+17:pos+20] = bytes(3)
                    count += 1
            else:
                x = expected[pos:pos+16]
                y = x[12:] + x[8:12] + x[4:8] + x[:4]
                expected[pos:pos+16] = y
                count += int(x != y)
        need(count, 'inactive negative control')
        print(old.split()[0], 'seeded wrong records', count)
    exe, _ = build(work, 'cache.cu', flags, library)
    run(work, exe)
    out = work / 'cache.out'
    need(sha(out) != GOLD['sha256']['cache.out'] and out.read_bytes() == expected, 'wrong fault pattern')


def main():
    cxx, lib, opt = sys.argv[1:]
    flags = [cxx, *FLAGS, '-O' + opt]
    library = Path(lib).resolve()
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='inline-ptx-cache-') as tmp:
        work = Path(tmp)
        GEN['generate'](work)
        for directory, category in ((HERE, 'source'), (work, 'generated')):
            for name, digest in GOLD[category].items():
                need(sha(directory / name) == digest, f'{name} changed, repeat the hardware capture')
        exe, report = build(work, 'cache.cu', flags, library)
        expected = collections.Counter(entry[2] for entry in CASES)
        need(len(CASES) == 691 and len(expected) == 269 and not report['refused'] and
             expected == report['lowered'], 'instruction matrix changed')
        run(work, exe)
        for name in ('cache.in', 'cache.out'):
            need(sha(work / name) == GOLD['sha256'][name], f'GB10 mismatch in {name}')
        run(work, sys.executable, '-IB', HERE / 'oracle.py', work)
        faults(work, flags, library)
        controls(work, flags, library)


if __name__ == '__main__':
    main()
