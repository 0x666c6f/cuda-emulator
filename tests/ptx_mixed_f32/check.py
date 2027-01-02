# SPDX-License-Identifier: Apache-2.0
"""check.py CXX LIBRARY OPT: the 56 mixed forms of mixed.cu through tools/inline_ptx.py, against the SHA-256 of each form in each
block that a GB10 gave (gb10.json), then against the exact oracle; a build with two forms swapped must fail just there."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from generate import FORMS, MUTATED  # noqa: E402

# ptxas 13.5 refuses these for sm_121a, or they are not of this family: the translator must too
REFUSED = ('mul.rn.f32.f16', 'add.ftz.f32.f16', 'fma.f32.bf16', 'add.rna.f32.f16', 'fma.rn.satfinite.f32.f16', 'add.rn.f16.f32')


def need(condition, message):
    if not condition:
        sys.exit(message)


def run(work, *command, **more):
    return subprocess.run([str(c) for c in command], cwd=work, check=True, timeout=600, **more)


def translate(work, flags, mutant, *, fmad_off=True, source=None):
    raw, out, report = work / 'raw.ii', work / 'translated.ii', work / 'report.json'
    if source is None:
        run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', *(['-DMUTANT'] if mutant else []), HERE / 'mixed.cu', '-o', raw)
    else:
        raw.write_text(source)
    command = [sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', raw, '-o', out, '--report', report, '--strict'] + (['--fmad-off'] if fmad_off else [])
    done = subprocess.run([str(c) for c in command], cwd=work, capture_output=True, text=True, timeout=300)
    return done, raw, out, report


def digests(text):
    d = {}
    for line in text.split('\n'):
        if line:
            k, f, h = line.split()
            d.setdefault(FORMS[int(f)], [None] * 17)[int(k)] = h
    return d


def main():
    cc, library, opt = sys.argv[1:]
    gold = json.loads((HERE / 'gb10.json').read_text())
    need(gold['source'] == hashlib.sha256((HERE / 'mixed.cu').read_bytes()).hexdigest(), 'mixed.cu is not the source of the capture')
    need(gold['device'].startswith('NVIDIA GB10 sm_121'), gold['device'])
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-ffp-contract=off',
             '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    with tempfile.TemporaryDirectory(prefix='ptx-mixed-') as path:
        work = Path(path)
        got = {}
        for mutant in (False, True):
            done, raw, out, report = translate(work, flags, mutant)
            need(done.returncode == 0, done.stderr)
            counts = dict.fromkeys(FORMS, 1)
            if mutant:
                for i, spelling in MUTATED.items():
                    counts[FORMS[i]] -= 1
                    counts[spelling] += 1
            counts = {k: v for k, v in counts.items() if v}
            need(json.loads(report.read_text()) == {'lowered': counts, 'refused': {}}, report.read_text())
            if not mutant:
                text = raw.read_text()
                # without --fmad-off a form with no rounding mode stops, as add.f32 and the like do
                done, *_ = translate(work, flags, False, fmad_off=False, source=text)
                need(done.returncode == 1 and 'add.f32.f16: default rounding requires --fmad-off' in done.stderr, done.stderr)
                for name in REFUSED:
                    need(text.count('"add.rn.f32.f16 %0') == 1, 'cannot find the form to replace')
                    done, *_ = translate(work, flags, False, source=text.replace('"add.rn.f32.f16 %0', f'"{name} %0'))
                    need(done.returncode == 1 and f'unsupported PTX {name}:' in done.stderr, (name, done.stderr[-300:]))
            exe = work / ('mutant' if mutant else 'mixed')
            run(work, *flags, out, library, '-o', exe)
            args = [] if mutant else ['dump', work / 'rows.bin']
            got[mutant] = digests(run(work, exe, *args, capture_output=True, text=True).stdout)
        normal, mutant = got[False], got[True]
        for form in FORMS:
            need(normal[form] == gold['digests'][form], f'{form}: blocks {[k for k in range(17) if normal[form][k] != gold["digests"][form][k]]} differ from the GB10')
        rows = (work / 'rows.bin').read_bytes()
        need(len(rows) == gold['rows_bytes'] and hashlib.sha256(rows).hexdigest() == gold['rows_sha256'], 'rows differ from the GB10')
        changed = [form for form in FORMS if mutant[form] != gold['digests'][form]]
        need(changed == [FORMS[i] for i in sorted(MUTATED)], f'the swapped build changed {changed}')
        for i, spelling in MUTATED.items():  # a swapped form gives exactly the GB10 digests of the form it was swapped for
            need(mutant[FORMS[i]] == gold['digests'][spelling], f'{FORMS[i]}: the swap is not {spelling}')
        oracle = run(work, sys.executable, '-IB', HERE / 'oracle.py', work / 'rows.bin', '61', capture_output=True, text=True).stdout
    print(oracle.strip())
    print(f'{len(FORMS)} forms in 17 blocks of 65,536 rows equal to a GB10 ({gold["rows_bytes"]:,} bytes); '
          f'the swapped build was caught in {", ".join(changed)}; {len(REFUSED)} other spellings refused.')


if __name__ == '__main__':
    main()
