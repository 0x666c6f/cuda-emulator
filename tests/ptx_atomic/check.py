# SPDX-License-Identifier: Apache-2.0
"""GB10 replay of ordered updates and unordered return-value histories."""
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
        run(work, flags[0], '-std=c++17', '-O2', HERE / 'check_words.cpp', '-o', exe)
        return
    src = {'off': 'rejections', 'bad': 'atomic'}.get(name, name)
    raw, dest, log = (work / (name + suffix) for suffix in ('.raw.ii', '.ii', '.json'))
    mode = [] if name == 'off' else ['-DCUDA_EMU_ATOMICS']
    run(work, *flags, '-x', 'c++', '-E', '-P', *mode, '-DCUDA_EMULATOR_TRANSLATE_PTX', '-I', work,
        HERE / (src + '.cu'), '-o', raw)
    if name == 'bad':
        text = raw.read_text()
        # First CAS ignores disagreement in the high word. The second row
        # of the unrolled switch exchanges a word with reversed halves.
        for old, new in (('"q"(compare)', '"q"((Q(L(compare))) | (Q(L(value >> 64)) << 64))'),
                         ('"q"(S(b))', '"q"(S((b << 64) | (b >> 64)))')):
            need(old in text, 'cannot seed ' + old)
            text = text.replace(old, new, 1)
        raw.write_text(text)
    strict = [] if src == 'rejections' else ['--strict']
    run(work, sys.executable, '-IB', TOOL, raw, '--report', log, '-o', dest, *strict)
    libs = [] if name == 'off' else ['-latomic']
    run(work, *flags, dest, library, *libs, '-o', exe)


def refusals(work):
    bad = {'outside': 'atom.shared.cas.b128', 'limited': 'atom.cas.b128', 'wrong-space': 'atom.global.exch.b128',
           'align-shared': 'atom.shared.exch.b128', 'low': 'atom.cas.b128'}
    bad.update(dict.fromkeys(('host', 'align', 'zero', 'high'), 'atom.exch.b128'))
    syntax = dict(width='atom.cas.b128', source='atom.exch.b128', address='atom.shared.exch.b128',
                  order='atom.acquire.sys.global.cas.b128', dsm='atom.cluster.shared::cluster.exch.b128',
                  arity='atom.cas.b128', pair='mov.b128', repeat='mov.b128', late='atom.add.b128')
    for key in [*bad, *syntax, 'off']:
        name = 'off' if key == 'off' else 'rejections'
        arg = 'edges' if key == 'off' else key
        p = subprocess.run([work / name, arg], cwd=work, capture_output=True, timeout=10)
        need(p.returncode == -signal.SIGABRT, (key, p.returncode))
        message = ('unsupported PTX ' + syntax[key] if key in syntax else
                   bad.get(key, 'atom.exch.b128: requires CUDA_EMU_ATOMICS'))
        need(message.encode() in p.stderr, (key, p.stderr))
    run(work, work / 'rejections', 'edges')
    print('19 refusals by name and both adjacent legal accesses passed')


def histories(work):
    gold = GOLD['sha256']
    run(work, work / 'contention')
    need(sha(work / 'history.in') == gold['history.in'], 'history input')
    run(work, work / 'oracle', 'contended')
    need(sha(work / 'normalized.out') == gold['normalized.out'], 'history result')
    # Force lane zero to return its own new value, forming a cycle.
    output = work / 'history.out'
    with output.open('r+b') as f, (work / 'history.in').open('rb') as source:
        f.seek(16 * 128)
        source.seek(32)
        f.write(source.read(16))
    p = subprocess.run([work / 'oracle', 'contended'], cwd=work, capture_output=True, timeout=10)
    need(p.returncode == 1 and b'exchange chain' in p.stderr, 'missed a cycle')


def main():
    cxx, lib, opt = sys.argv[1:]
    flags = [cxx, *FLAGS, '-O' + opt]
    library = Path(lib).resolve()
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='inline-ptx-atomic-') as tmp:
        work = Path(tmp)
        coverage = runpy.run_path(str(HERE / 'generate.py'))['generate'](work)
        for file, digest in GOLD['source'].items():
            path = work / file if file.endswith('.inc') else HERE / file
            need(sha(path) == digest, 'refresh the hardware capture for ' + file)
        gold = GOLD['sha256']
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {k: pool.submit(build, work, flags, library, k)
                    for k in ('oracle', 'atomic', 'contention', 'bad', 'rejections', 'off')}
            jobs['oracle'].result()
            jobs['atomic'].result()
            names = json.loads((work / 'atomic.json').read_text())['lowered']
            need(set(names) == coverage and sum(names.values()) == 44 * 6, 'missing PTX form')
            run(work, work / 'atomic')
            for suffix in ('.in', '.out'):
                path = work / ('atomic' + suffix)
                need(sha(path) == gold[path.name] == gold['native' + suffix], 'GB10 ' + suffix)
            run(work, work / 'oracle', 'ordered')
            jobs['contention'].result()
            histories(work)
            jobs['bad'].result()
            (work / 'atomic.out').unlink()
            run(work, work / 'bad')
            need(sha(work / 'atomic.in') == gold['atomic.in'], 'fault changed inputs')
            need(sha(work / 'atomic.out') != gold['atomic.out'], 'missed PTX fault')
            run(work, work / 'oracle', 'fault')
            jobs['rejections'].result()
            jobs['off'].result()
            refusals(work)


if __name__ == '__main__':
    main()
