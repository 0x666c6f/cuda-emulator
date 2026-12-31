# SPDX-License-Identifier: Apache-2.0
"""Replay same-format conversions on edge and pseudorandom inputs, preserving independent output columns."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLD = json.loads((HERE / 'gb10.json').read_text())
FORMS = (
    'cvt.f16.f16', 'cvt.sat.f16.f16', 'cvt.bf16.bf16', 'cvt.f32.f32',
    'cvt.ftz.f32.f32', 'cvt.sat.f32.f32', 'cvt.ftz.sat.f32.f32',
    'cvt.f64.f64', 'cvt.sat.f64.f64',
)
SUPPORTED = tuple(op for i, op in enumerate(FORMS) if i not in (3, 7))
ROWS = 131072
ROW = struct.Struct('<9Q')
WORD = struct.Struct('<Q')


def need(condition, message):
    if not condition:
        sys.exit(message)


def panel(path):
    raw = Path(path).read_bytes()
    need(len(raw) == ROWS * ROW.size, 'unexpected same-format CVT panel size')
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
    counts = dict.fromkeys(SUPPORTED, 1)
    if mutant:
        del counts[FORMS[4]]
    need(actual == {'lowered': counts, 'refused': {}}, actual)
    exe = work / 'convert'
    run(work, *flags, translated, library, '-o', exe)
    run(work, exe)
    if not mutant:
        text = raw.read_text()
        for original, invalid in ((FORMS[2], 'cvt.sat.bf16.bf16'),
                                  (FORMS[8], 'cvt.ftz.f64.f64'),
                                  (FORMS[8], FORMS[7]), (FORMS[4], FORMS[3])):
            need(text.count(original) == 1, 'cannot introduce a native unsupported variant')
            raw.write_text(text.replace(original, invalid))
            refused = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=120)
            need(refused.returncode == 1 and f'unsupported PTX {invalid}:' in refused.stderr,
                 refused.stderr)
    return panel(work / 'pairs.bin')


def main():
    cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE',
             '-fno-extern-tls-init', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY',
             '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    need(GOLD['source'] == hashlib.sha256((HERE / 'convert.cu').read_bytes()).hexdigest(),
         'capture source digest mismatch')
    for op in FORMS:
        equal = GOLD['normal']['columns'][op] == GOLD['low']['columns'][op]
        need(equal == (op in SUPPORTED), f'unexpected optimization dependence for {op}')
    with tempfile.TemporaryDirectory() as path:
        normal = replay(Path(path), flags, library, False)
        mutant = replay(Path(path), flags, library, True)
    for name, result in (('normal', normal), ('mutant', mutant)):
        for form in SUPPORTED:
            need(result['columns'][form] == GOLD[name]['columns'][form], f'{name}: {form} mismatch')
    changed = [op for op in FORMS if normal['columns'][op] != mutant['columns'][op]]
    need(changed == [FORMS[4]], changed)
    need(mutant['columns'][FORMS[4]] == GOLD['normal']['columns'][FORMS[3]],
         'removing FTZ must reproduce the plain FP32 conversion')
    print(f'Seven GB10 columns match on all {ROWS:,} inputs. Only the mutated column changes.')


if __name__ == '__main__':
    main()
