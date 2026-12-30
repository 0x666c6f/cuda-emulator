# SPDX-License-Identifier: Apache-2.0
"""Verify the masked warp operations, lane equations and refusal paths."""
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
    subprocess.run(cmd, check=True, cwd=work, timeout=180)


def build(work, flags, library, name):
    exe = work / name
    if name == 'oracle':
        run(work, flags[0], '-std=c++17', '-O2', HERE / 'oracle.cpp', '-o', exe)
        return
    original = work / (name + '.raw.ii')
    translated = work / (name + '.lowered.ii')
    report = work / (name + '.json')
    name_in = 'groups' if name == 'wrong' else name
    run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX',
        HERE / (name_in + '.cu'), '-o', original)
    if name == 'wrong':
        text = original.read_text()
        for op, fault in [('vote.sync.uni.pred', 'vote.sync.any.pred'), ('"xor.b32"', '"or.b32"')]:
            need(text.count(op) == 1, 'cannot introduce ' + op + ' fault')
            text = text.replace(op, fault)
        original.write_text(text)
    strict = [] if name == 'rejections' else ['--strict']
    run(work, sys.executable, '-IB', TOOL, original, '-o', translated, '--report', report, *strict)
    if name == 'groups':
        rows = json.loads(report.read_text())
        allow = runpy.run_path(str(TOOL))['WARP']
        need(len(allow) == 27 and set(rows['lowered']) == allow and not rows['refused'], rows)
    run(work, *flags, translated, library, '-o', exe)


def check(work, name):
    run(work, work / name)
    for suffix in ('.in', '.out'):
        file = name + suffix
        digest = sha(work / file)
        need(digest == GOLD['sha256'][file], 'GB10 mismatch in ' + file)
        if name == 'groups':
            need(digest == GOLD['sha256']['native' + suffix], 'native CUDA mismatch in ' + file)
    print(name, (work / (name + '.out')).stat().st_size, 'output bytes match')


def rejections(work):
    run(work, work / 'rejections', 'u32')
    cases = {'no-member': 'redux.sync.add.u32', 'empty': 'bar.warp.sync', 'missing': 'shfl.sync.idx.b32',
             'site': 'match.any.sync.b32', 'absent': 'does not take part', 'active': 'activemask.b32',
             'sm': 'mov.u32', 'unwritten': 'vote.sync.ballot.b32', 'dest': 'match.any.sync.b32',
             'wrong': 'match.all.sync.b64', 'missing-mask': 'shfl.sync.bfly.b32', 'select': 'selp.u32',
             'bound': 'bar.warp.sync', 'redux': 'redux.sync.min.f32'}
    for key, message in cases.items():
        p = subprocess.run([work / 'rejections', key], cwd=work, timeout=10, capture_output=True)
        need(p.returncode == -signal.SIGABRT and message.encode() in p.stderr, (key, p.returncode, p.stderr))
    print(len(cases), 'refusals checked')


def faults(work):
    def read():
        return array('I', (work / 'groups.out').read_bytes())

    actual = read()
    run(work, work / 'wrong')
    need(sha(work / 'groups.in') == GOLD['sha256']['groups.in'], 'fault changed inputs')
    wrong = read()
    need(len(actual) == len(wrong) == 44 * 65536, 'wrong output length')
    changed = {j: sum(a != b for a, b in zip(actual[j::44], wrong[j::44])) for j in range(44)}
    need({k for k in changed if changed[k]} == {22, 38}, changed)
    print(changed[22], 'vote and', changed[38], 'redux errors detected')


def main():
    cxx, lib, opt = sys.argv[1:]
    flags = [cxx, *FLAGS, '-O' + opt]
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='inline-ptx-warp-') as tmp:
        work = Path(tmp)
        for file, digest in GOLD['source'].items():
            need(sha(HERE / file) == digest, f'{file} changed, repeat the hardware capture')
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {k: pool.submit(build, work, flags, Path(lib).resolve(), k)
                    for k in ('groups', 'shuffle', 'rejections', 'oracle', 'wrong')}
            for name in ('groups', 'shuffle'):
                jobs[name].result()
                check(work, name)
            jobs['oracle'].result()
            run(work, work / 'oracle')
            jobs['rejections'].result()
            rejections(work)
            jobs['wrong'].result()
            faults(work)


if __name__ == '__main__':
    main()
