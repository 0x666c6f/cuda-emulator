# SPDX-License-Identifier: Apache-2.0
"""Check every result and reject ambiguous FP64 results, even in valid PTX."""
import hashlib
import json
import mmap
from pathlib import Path
import re
import resource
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
    subprocess.run(cmd, check=True, cwd=work, timeout=100)


def build(work, flags, library, name, wrong=False):
    original, translated = work / 'raw.ii', work / 'lowered.ii'
    exe, report = work / 'test', work / 'ops.json'
    run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / (name + '.cu'), '-o', original)
    if wrong:
        text = original.read_text()
        # Introduce two plausible mistakes in the real PTX. The unused
        # comparison columns contain the exact expected wrong answers.
        for pattern, replacement in [(r'"min"\s*""\s*".f16"', '"min.NaN.f16"'),
                                     (r'"min"\s*""\s*".f32"', '"max.f32"')]:
            text, n = re.subn(pattern, replacement, text)
            need(n == 1, 'cannot seed the wrong instruction')
        original.write_text(text)
    strict = ['--strict'] if name != 'negative' else []
    run(work, *TOOL, original, '-o', translated, '--report', report, *strict)
    if name == 'extrema' and not wrong:
        ops = json.loads(report.read_text())
        need(len(ops['lowered']) == 74 and sum(ops['lowered'].values()) == 82 and not ops['refused'], ops)
    run(work, *flags, translated, library, '-o', exe)
    return exe


def trap(work, expected, *cmd):
    p = subprocess.run(cmd, capture_output=True, timeout=25, cwd=work)
    need(p.returncode == -signal.SIGABRT and expected.encode() in p.stderr, (cmd, p.returncode, p.stderr))


def faults(work, flags, library):
    correct = work / 'good.out'
    actual = work / 'extrema.out'
    actual.rename(correct)
    run(work, build(work, flags, library, 'extrema', wrong=True))
    need(sha(actual) != GOLD['sha256']['extrema.out'], 'faults missed')
    nan_errors = zero_errors = 0
    with correct.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as data:
        with memoryview(data).cast('I') as bits:
            for i in range(0, len(bits), 84):
                nan_errors += bits[i] != bits[i+1]
                zero_errors += bits[i+48] == 0x80000000 and bits[i+52] == 0
                bits[i], bits[i+48] = bits[i+1], bits[i+52]
        need(sha(actual) == hashlib.sha256(data).hexdigest(), 'unexpected fault pattern')
    need(nan_errors and zero_errors, 'negative controls had no effect')
    print(nan_errors, 'NaN selections and', zero_errors, 'signed-zero decisions detected')


def main():
    cxx, lib, opt = sys.argv[1:]
    flags = [cxx, *FLAGS, '-O' + opt]
    library = Path(lib).resolve()
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='inline-ptx-extrema-') as tmp:
        work = Path(tmp)
        for file, digest in GOLD['source'].items():
            need(sha(HERE / file) == digest, f'{file} changed, repeat the hardware capture')
        exe = build(work, flags, library, 'extrema')
        run(work, exe)
        for name in ('extrema.in', 'extrema.out'):
            path = work / name
            need(sha(path) == GOLD['sha256'][name], f'GB10 mismatch in {name}')
            print(name, path.stat().st_size // 4, 'words', sha(path))
        trap(work, 'min.f64: ambiguous NaN payloads', exe, '--collision')
        need(sha(work / 'collision.in') == GOLD['sha256']['collision.in'], 'different collision inputs')
        trap(work, 'min.f64: ambiguous NaN payloads', build(work, flags, library, 'holdout'))
        need(sha(work / 'holdout.in') == GOLD['sha256']['holdout.in'], 'different holdout inputs')
        faults(work, flags, library)
        bad = build(work, flags, library, 'negative')
        for mode, reason in [('payload', 'max.f64: ambiguous'), ('sign', 'min.f64: ambiguous'),
                             ('double', 'min.NaN.f64'), ('xor', 'max.xorsign.f32'), ('abs', 'min.abs.f32'),
                             ('arity', 'max.xorsign.abs.f32'), ('flush', 'max.ftz.bf16'),
                             ('kind', 'expected initialized h'), ('register', 'expected writable d'),
                             ('vector', 'max.f32x2')]:
            trap(work, reason, bad, mode)
        print('two device-context guard tests and ten negative cases passed')


if __name__ == '__main__':
    main()
