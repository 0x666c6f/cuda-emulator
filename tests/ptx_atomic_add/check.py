# SPDX-License-Identifier: Apache-2.0
"""GB10 replay of floating updates and independent component histories."""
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
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run(work, *cmd):
    subprocess.run(cmd, check=True, cwd=work, timeout=120)


def build(work, flags, library, name):
    exe = work / name
    if name == 'oracle':
        run(work, flags[0], '-std=c++17', '-O2', HERE / 'oracle.cpp', '-o', exe)
        return
    src = {'off': 'rejections', 'bad': 'ordered'}.get(name, name)
    raw, dest, log = (work / (name + suffix) for suffix in ('.raw.ii', '.ii', '.json'))
    mode = [] if name == 'off' else ['-DCUDA_EMU_ATOMICS']
    run(work, *flags, '-x', 'c++', '-E', '-P', *mode, '-DCUDA_EMULATOR_TRANSLATE_PTX', '-I', work,
        HERE / (src + '.cu'), '-o', raw)
    if name == 'bad':
        text = raw.read_text()
        # Change only the PTX. Preserve the inputs, the old values and the guards.
        changes = [('".add.v4.f32', '".add.noftz.v4.f32'), ('{%3,%4};', '{%4,%3};'),
                   ('"f16x2" " %0,[%1],%2;', '"bf16x2" " %0,[%1],%2;')]
        for old, new in changes:
            need(old in text, 'cannot seed ' + old)
            text = text.replace(old, new, 1)
        raw.write_text(text)
    strict = [] if src == 'rejections' else ['--strict']
    run(work, sys.executable, '-IB', TOOL, raw, '--report', log, '-o', dest, *strict)
    libs = [] if name == 'off' else ['-latomic']
    run(work, *flags, dest, library, *libs, '-o', exe)


def refusals(work):
    bad = dict(outside='atom.shared.add.noftz.f16', limited='atom.add.noftz.f16x2', vector='atom.add.v2.f32')
    bad.update(dict.fromkeys(('host', 'align', 'space', 'left', 'right', 'zero', 'stack', 'peer', 'bound', 'param'), 'atom.global.add.v2.f32'))
    syntax = dict(width='atom.add.noftz.bf16', source='atom.add.noftz.bf16', address='red.shared.add.f32',
                  order='red.release.sys.global.add.f32', red='red.global.add.f32', pair='atom.add.v2.f32',
                  repeat='atom.add.v2.f32', late='red.shared.add.f16')
    for key in [*bad, *syntax, 'off']:
        name = 'off' if key == 'off' else 'rejections'
        arg = 'edges' if key == 'off' else key
        p = subprocess.run([work / name, arg], cwd=work, capture_output=True, timeout=10)
        need(p.returncode == -signal.SIGABRT, (key, p.returncode))
        reason = ('unsupported PTX ' + syntax[key] if key in syntax else
                  bad.get(key, 'atom.global.add.v2.f32: requires CUDA_EMU_ATOMICS'))
        need(reason.encode() in p.stderr, (key, p.stderr))
    run(work, work / 'rejections', 'edges')
    print(len(bad) + len(syntax) + 1, 'named refusals plus adjacent legal vector writes')


def ordered(work):
    gold = GOLD['sha256']
    for n in ('2', '1'):
        for part in ('in', 'out'):
            (work / ('ordered.' + part)).unlink(missing_ok=True)
        run(work, work / 'ordered', *(['--holdout'] if n == '2' else []))
        run(work, work / 'oracle')
        for part in ('in', 'out'):
            name = 'ordered.' + part
            need(sha(work / name) == gold[f'ptx-{n}/{name}'] == gold[f'native-{n}/{name}'], 'ordered ' + part)


def faults(work):
    good = work / 'ordered.out'
    baseline = work / 'original.out'
    good.rename(baseline)
    run(work, work / 'bad')
    need(sha(work / 'ordered.in') == GOLD['sha256']['ptx-1/ordered.in'], 'changed fault input')
    need(good.stat().st_size == baseline.stat().st_size, 'fault size')
    changed = [0] * 14
    with baseline.open('rb') as a, good.open('rb') as b:
        for i in range(131072):
            x, y = a.read(448), b.read(448)
            for k in (0, 3, 7, 11):
                start, end = k * 32 + 16, (k + 1) * 32
                changed[k] += x[start:end] != y[start:end]
                y = y[:start] + x[start:end] + y[end:]
            need(x == y, 'unrelated changes in fault row ' + str(i))
    need([changed[k] for k in (0, 3, 7, 11)] == [111746, 19205, 98673, 98673], changed)
    need(changed[7] == changed[11], 'shared fault')
    print('wrong element order', changed[0], 'FTZ', changed[3], 'wrong type per memory', changed[7])


def main():
    cxx, lib, opt, *args = sys.argv[1:]
    need(args in ([], ['--every']), 'use --every to run all ordered short pairs')
    flags = [cxx, *FLAGS, '-O' + opt]
    library = Path(lib).resolve()
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='inline-ptx-add-') as tmp:
        work = Path(tmp)
        runpy.run_path(str(HERE / 'generate.py'))['generate'](work)
        for file, digest in GOLD['source'].items():
            path = work / file if file.endswith(('.inc', '.txt')) else HERE / file
            need(sha(path) == digest, 'refresh the hardware capture for ' + file)
        gold = GOLD['sha256']
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {k: pool.submit(build, work, flags, library, k)
                    for k in ('forms', 'ordered', 'oracle', 'sweep', 'contention', 'bad', 'rejections', 'off')}
            jobs['ordered'].result()
            jobs['oracle'].result()
            direct = json.loads((work / 'ordered.json').read_text())['lowered']
            need(set(direct) == set(GOLD['native']), 'CUDA intrinsic instruction mismatch')
            ordered(work)
            jobs['forms'].result()
            forms = json.loads((work / 'forms.json').read_text())['lowered']
            names = set((work / 'names.txt').read_text().splitlines())
            supported = set(runpy.run_path(str(TOOL))['FLOAT_ADDS'])
            need(supported == names == set(forms) and sum(forms.values()) == 292, 'opcode inventory')
            run(work, work / 'forms')
            for name in ('forms.in', 'forms.out'):
                need(sha(work / name) == gold['matrix-first/' + name] == gold['matrix-second/' + name], name)
            jobs['contention'].result()
            run(work, work / 'contention')
            need(sha(work / 'histories.out') == gold['history-first/histories.out'] ==
                 gold['history-second/histories.out'], 'component histories')
            jobs['bad'].result()
            faults(work)
            jobs['rejections'].result()
            jobs['off'].result()
            refusals(work)
            jobs['sweep'].result()
        planes = ['sample'] + ([str(i) for i in range(16)] if args else [])
        for form in ('f16', 'bf16'):
            for plane in planes:
                subprocess.run([work / 'sweep', form, plane], cwd=work, check=True, timeout=3600)
                name = f'{form}-{plane}.out'
                need(sha(work / name) == gold['sweep/' + name], name)


if __name__ == '__main__':
    main()
