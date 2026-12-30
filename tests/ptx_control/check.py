# SPDX-License-Identifier: Apache-2.0
"""Full CTA handoffs, async copy capture and two altered-PTX controls."""
from array import array
from concurrent.futures import ThreadPoolExecutor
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
    name_in = name.split('-')[-1]
    run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', '-I', work,
        HERE / (name_in + '.cu'), '-o', original)
    if name == 'wrong-barriers':
        text = original.read_text()
        # Change only the six negated population counts. Leave the other votes intact.
        for clip, n in [('""', 4), ('".aligned"', 2)]:
            old = '".red.popc" ' + clip + ' ".u32" " %0,%2," "%3,!p"'
            need(text.count(old) == n, 'population-count instruction changed')
            text = text.replace(old, old.replace('!p', 'p'))
        original.write_text(text)
    if name == 'wrong-copies':
        text = original.read_text()
        old = 'setp.ne.u32 p,%2,0; cp.async.'
        need(text.count(old) == 64, 'ignore-src instruction changed')
        original.write_text(text.replace(old, 'setp.ne.u32 p,%2,%2; cp.async.'))
    strict = [] if name == 'rejections' else ['--strict']
    run(work, sys.executable, '-IB', TOOL, original, '-o', translated, '--report', report, *strict)
    if name in ('barriers', 'copies'):
        rows = json.loads(report.read_text())
        allow = runpy.run_path(str(TOOL))
        wanted = allow['BARRIER' if name == 'barriers' else 'COPIES']
        need(len(wanted) == (24 if name == 'barriers' else 32) and not rows['refused'], rows)
        for key in wanted:
            count = 2 if name == 'barriers' else 3 * len(wanted[key])
            need(rows['lowered'].get(key) == count, (key, rows))
    run(work, *flags, translated, library, '-o', exe)


def check(work, name, stem):
    run(work, work / name)
    for suffix in ('.in', '.out'):
        file = stem + suffix
        digest = sha(work / file)
        need(digest == GOLD['sha256'][file], 'GB10 mismatch in ' + file)
        need(digest == GOLD['sha256']['native-' + file], 'native CUDA mismatch in ' + file)
    print(name, (work / (stem + '.out')).stat().st_size, 'output bytes match')


def rejections(work):
    run(work, work / 'rejections', 'valid')
    cases = {'id': 'barrier.sync', 'count': 'barrier.cta.sync', 'zero': 'bar.sync',
             'mismatch': 'bar.cta.sync', 'sites': 'different barriers', 'arrive': 'barrier.arrive',
             'value': 'bar.red.popc.u32', 'result': 'bar.red.and.pred', 'miss': 'never waited',
             'arity': 'cp.async.wait_all', 'width': 'cp.async.cg.shared::cta.global',
             'uninit': 'cp.async.ca.shared.global', 'overflow': 'cp.async: source size exceeds',
             'policy': 'cache_hint: unsupported cache policy'}
    for key, message in cases.items():
        p = subprocess.run([work / 'rejections', key], cwd=work, timeout=10, capture_output=True)
        need(p.returncode == -signal.SIGABRT and message.encode() in p.stderr, (key, p.returncode, p.stderr))
    print(len(cases), 'refusals checked')


def faults(work, name, stem, unit, expected):
    def read():
        return array(unit, (work / (stem + '.out')).read_bytes())

    correct = read()
    run(work, work / ('wrong-' + name))
    need(sha(work / (stem + '.in')) == GOLD['sha256'][stem + '.in'], 'fault changed inputs')
    wrong = read()
    need(len(correct) == len(wrong), 'wrong output length')
    changed = sum(a != b for a, b in zip(correct, wrong))
    need(changed == expected, (stem, changed))
    print(changed, 'barrier words' if unit == 'I' else 'copy bytes', 'changed by wrong PTX')


def main():
    cxx, lib, opt = sys.argv[1:]
    flags = [cxx, *FLAGS, '-O' + opt]
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='inline-ptx-control-') as tmp:
        work = Path(tmp)
        runpy.run_path(str(HERE / 'generate.py'))['generate'](work)
        for file, digest in GOLD['source'].items():
            parent = work if file.endswith('.inc') else HERE
            need(sha(parent / file) == digest, f'{file} changed, repeat the hardware capture')
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {k: pool.submit(build, work, flags, Path(lib).resolve(), k)
                    for k in ('barriers', 'copies', 'rejections', 'oracle', 'wrong-barriers', 'wrong-copies')}
            for name, stem in (('barriers', 'barrier'), ('copies', 'copy')):
                jobs[name].result()
                check(work, name, stem)
            jobs['oracle'].result()
            run(work, work / 'oracle')
            jobs['rejections'].result()
            rejections(work)
            jobs['wrong-barriers'].result()
            faults(work, 'barriers', 'barrier', 'I', 1141632)
            jobs['wrong-copies'].result()
            faults(work, 'copies', 'copy', 'B', 1441792)


if __name__ == '__main__':
    main()
