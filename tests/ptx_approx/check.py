# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 approximations, independently projected native calls and wrong-PTX controls."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import resource
import signal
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
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run(work, *cmd):
    subprocess.run(cmd, check=True, cwd=work, timeout=360)


def build(work, flags, library, name):
    exe = work / name
    if name in ('validate', 'fit'):
        run(work, flags[0], '-std=c++17', '-O2', HERE / (name + '.cpp'), '-o', exe)
        return
    source = HERE / (name + '.cu')
    if name == 'wrong':
        text = (HERE / 'approx.cu').read_text()
        # Mutate the instruction or its operand, never the expected result.
        for old, new in (('sin.approx.2pi.ftz.f32', 'sin.approx.ftz.f32'),
                         ('"sqrt.approx.ftz.f32"', '"sqrt.approx.f32"'),
                         ('div.full.f32', 'div.approx.f32'),
                         ('rsqrt.approx.f64', 'rsqrt.approx.ftz.f64'),
                         ('"r"(packed)', '"r"(U((packed << 16) | (packed >> 16)))')):
            need(text.count(old) == 1, 'cannot locate ' + old)
            text = text.replace(old, new)
        source = work / 'wrong.cu'
        source.write_text(text)
    raw, dest, log = (work / (name + suffix) for suffix in ('.raw.ii', '.ii', '.json'))
    run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', source, '-o', raw)
    strict = [] if name == 'rejections' else ['--strict']
    run(work, sys.executable, '-IB', TOOL, raw, '--report', log, '-o', dest, *strict)
    ops = json.loads(log.read_text())
    if name == 'approx':
        need(len(ops['lowered']) == 34 and sum(ops['lowered'].values()) == 38, ops)
    if name == 'rejections':
        need(sum(ops['refused'].values()) == 12, ops)
    run(work, *flags, dest, library, '-o', exe)


def rejections(work):
    run(work, work / 'rejections', 'mix')
    bad = dict(unit='sin.approx.2pi.f32', order='cos.approx.ftz.2pi.f32', wide='rcp.approx.f64',
               full='div.full.f64', round='div.approx.rn.f32', ftz='tanh.approx.ftz.f32',
               small='ex2.approx.ftz.f16', bfloat='ex2.approx.bf16x2', shape='tanh.approx.f16x2',
               argc='div.approx.ftz.f32', source='rsqrt.approx.f64', late='sqrt.approx.f64')
    for key, op in bad.items():
        p = subprocess.run([work / 'rejections', key], cwd=work, timeout=10, capture_output=True)
        need(p.returncode == -signal.SIGABRT and ('unsupported PTX ' + op).encode() in p.stderr,
             (key, p.returncode, p.stderr))
    print('12 named refusals, one public device-math alias check')


def panels(work):
    gold = GOLD['sha256']
    for panel in ('a', 'b'):
        run(work, work / 'approx', *(['--holdout'] if panel == 'b' else []))
        src, result = work / (panel + '.in'), work / (panel + '.out')
        need(sha(src) == gold[src.name] and sha(result) == gold[result.name], 'GB10 ' + panel)
        arguments = [work / 'validate', result]
        if panel == 'a':
            src.rename(work / 'original.in')
            reference = work / 'original.out'
            result.rename(reference)
            run(work, work / 'wrong')
            need(sha(src) == gold[src.name] and sha(result) != gold[result.name], 'fault inputs or outputs')
            arguments = [work / 'validate', reference, result]
        run(work, *arguments)
        for tag, file in (('native-', 'keep.raw'), ('native-ftz-', 'flush.raw')):
            need(sha(work / file) == gold[tag + panel + '.out'], 'native projection ' + tag + panel)
        print(panel, '37 words per row and both native projections match GB10')


def main():
    cxx, lib, opt, *args = sys.argv[1:]
    need(args in ([], ['--every']), 'use --every to replay the full exponent sweep')
    flags = [cxx, *FLAGS, '-O' + opt]
    library = Path(lib).resolve()
    for name, digest in GOLD['source'].items():
        need(sha(HERE / name) == digest, 'refresh the hardware capture for ' + name)
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='inline-ptx-approx-') as tmp:
        work = Path(tmp)
        with ThreadPoolExecutor(max_workers=2) as pool:
            names = ('approx', 'rejections', 'wrong', 'validate', 'periods', 'sweep', 'fit')
            tasks = {n: pool.submit(build, work, flags, library, n) for n in names}
            tasks['rejections'].result()
            rejections(work)
            for name in ('approx', 'wrong', 'validate'):
                tasks[name].result()
            panels(work)
            tasks['periods'].result()
            run(work, work / 'periods', *([] if args else ['--sample']))
            for name in ('periods.out', 'high.out'):
                need(sha(work / name) == GOLD['sha256' if args else 'sample'][name], name)
            tasks['sweep'].result()
            run(work, work / 'sweep')
            for name in ('sweep.in', 'sweep.out'):
                need(sha(work / name) == GOLD['sha256'][name], name)
            tasks['fit'].result()
            coeff = work / 'segments.inc'
            with coeff.open('wb') as stream:
                subprocess.run([work / 'fit', work / 'sweep.out'], stdout=stream, check=True, timeout=90)
            need(sha(coeff) == GOLD['coefficients'], 'the integer root model changed')
            block = '\n'.join('    ' + line for line in coeff.read_text().splitlines())
            need(block in (ROOT / 'emu' / 'ptx_inline.h').read_text(), 'coefficient table is out of sync')
        print('complete mantissas and', 'all' if args else 'sampled', 'exponent sweeps match GB10')


if __name__ == '__main__':
    main()
