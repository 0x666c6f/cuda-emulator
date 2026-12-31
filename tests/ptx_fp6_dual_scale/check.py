# SPDX-License-Identifier: Apache-2.0
"""Replay native conversion with a frozen GB10 panel."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FORMS = ('cvt.rn.scaled::n2::ue8m0.bf16x2.e2m3x2',
 'cvt.rn.relu.scaled::n2::ue8m0.bf16x2.e2m3x2',
 'cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.e2m3x2',
 'cvt.rn.relu.satfinite.scaled::n2::ue8m0.bf16x2.e2m3x2',
 'cvt.rn.scaled::n2::ue8m0.bf16x2.e3m2x2',
 'cvt.rn.relu.scaled::n2::ue8m0.bf16x2.e3m2x2',
 'cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.e3m2x2',
 'cvt.rn.relu.satfinite.scaled::n2::ue8m0.bf16x2.e3m2x2')
MUTATED = (0, 6)
REPLACEMENTS = (0, 4)
INVALID = ('cvt.rm.relu.satfinite.scaled::n2::ue8m0.bf16x2.e3m2x2', 'cvt.rn.relu.satfinite.scaled::n2::f32.bf16x2.e3m2x2')
ROW = struct.Struct("<8I")
ROWS = 65536
WORD = struct.Struct('<I')


def need(condition, message):
    if not condition:
        sys.exit(message)


def panel(raw):
    need(len(raw) == ROWS * ROW.size, 'unexpected native panel size')
    columns = [hashlib.sha256() for _ in FORMS]
    for row in ROW.iter_unpack(raw):
        for column, word in zip(columns, row):
            column.update(WORD.pack(word))
    return {'panel': hashlib.sha256(raw).hexdigest(),
            'columns': dict(zip(FORMS, (column.hexdigest() for column in columns)))}


def run(work, *command):
    subprocess.run(command, cwd=work, check=True, timeout=120)


def replay(work, flags, library, mutant):
    raw, translated, report = (work / f for f in ('raw.ii', 'translated.ii', 'report.json'))
    options = ['-DMUTANT'] if mutant else []
    run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX',
        *options, HERE / 'convert.cu', '-o', raw)
    command = [sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py', raw,
               '-o', translated, '--report', report, '--strict']
    run(work, *command)
    actual = json.loads(report.read_text())
    counts = dict.fromkeys(FORMS, 1)
    if mutant:
        for source, replacement in zip(MUTATED, REPLACEMENTS):
            counts[FORMS[source]] -= 1
            counts[FORMS[replacement]] += 1
        counts = {name: count for name, count in counts.items() if count}
    need(actual == {'lowered': counts, 'refused': {}}, actual)
    exe = work / 'convert'
    run(work, *flags, translated, library, '-o', exe)
    run(work, exe)
    if not mutant:
        text = raw.read_text()
        original = FORMS[-1]
        need(text.count(original) == 1, 'cannot introduce a native unsupported variant')
        for invalid in INVALID:
            raw.write_text(text.replace(original, invalid))
            refused = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=120)
            need(refused.returncode == 1 and f'unsupported PTX {invalid}:' in refused.stderr,
                 refused.stderr)
        # Pad bits are required to be zero by the ISA. Keep this runtime
        # refusal separate from the hardware corpus of legal operands.
        expression = 'const uint16_t packed = uint16_t((peer & 63u) << 8 | (i & 63u));'
        need(text.count(expression) == 1, 'cannot introduce a nonzero FP6 pad bit')
        raw.write_text(text.replace(expression, expression.replace(' | (i', ' | 64u | (i')))
        run(work, *command)
        invalid_exe = work / 'invalid-padding'
        run(work, *flags, translated, library, '-o', invalid_exe)
        refused = subprocess.run(['/bin/sh', '-c', 'ulimit -c 0; exec "$1"', 'fp6-padding',
                                  invalid_exe], cwd=work, capture_output=True, text=True, timeout=120)
        need(refused.returncode != 0 and 'requires zero padding bits' in refused.stderr,
             refused.stderr)
    return (work / 'pairs.bin').read_bytes()


def main():
    gold = json.loads((HERE / 'gb10.json').read_text())
    cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE',
             '-fno-extern-tls-init', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY',
             '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    need(gold['source'] == hashlib.sha256((HERE / 'convert.cu').read_bytes()).hexdigest(),
         'capture source digest mismatch')
    need(gold['normal'] == gold['low'], 'GB10 layouts disagree')
    with tempfile.TemporaryDirectory() as path:
        normal = replay(Path(path), flags, library, False)
        mutant = replay(Path(path), flags, library, True)
    for name, raw in (('normal', normal), ('mutant', mutant)):
        result = panel(raw)
        for form in FORMS:
            need(result['columns'][form] == gold[name]['columns'][form], f'{name}: {form} mismatch')
        need(result == gold[name], f'{name}: panel mismatch')
    changed = dict.fromkeys(FORMS, 0)
    for base, changed_row in zip(ROW.iter_unpack(normal), ROW.iter_unpack(mutant)):
        for form, before, after in zip(FORMS, base, changed_row):
            changed[form] += before != after
    need(changed == gold['changed_rows'], changed)
    need([op for op, count in changed.items() if count] == [FORMS[i] for i in MUTATED], changed)
    print(f'{len(FORMS)} GB10 columns match on all {ROWS:,} rows per panel. Both seeded faults were detected.')


if __name__ == '__main__':
    main()
