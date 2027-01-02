# SPDX-License-Identifier: Apache-2.0
"""Replay an exhaustive per-lane binary16 sweep, preserving independent output columns."""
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
FORMS = ('cvt.rn.satfinite.e4m3x2.f16x2', 'cvt.rn.satfinite.relu.e4m3x2.f16x2',
         'cvt.rn.satfinite.e5m2x2.f16x2', 'cvt.rn.satfinite.relu.e5m2x2.f16x2')
ROW = struct.Struct('<4I')
WORD = struct.Struct('<I')


def need(condition, message):
    if not condition:
        sys.exit(message)


def panel(path):
    raw = Path(path).read_bytes()
    need(len(raw) == 65536 * ROW.size, 'unexpected FP8 panel size')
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
        *options, HERE / 'narrow.cu', '-o', raw)
    command = [sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py', raw,
               '-o', translated, '--report', report, '--strict']
    run(work, *command)
    actual = json.loads(report.read_text())
    counts = dict.fromkeys(FORMS, 1)
    if mutant:
        counts[FORMS[0]] = 2
        del counts[FORMS[1]]
    need(actual == {'lowered': counts, 'refused': {}}, actual)
    exe = work / 'narrow'
    run(work, *flags, translated, library, '-o', exe)
    run(work, exe)
    if not mutant:
        text = raw.read_text()
        original = FORMS[3]
        need(text.count(original) == 1, 'cannot introduce a native unsupported variant')
        # CUDA 13.5 ptxas rejects both on sm_121a; a .bf16x2 source is a valid form there.
        for invalid in (original.replace('.rn.', '.rz.'), original.replace('.f16x2', '.u16x2')):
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
    need(GOLD['source'] == hashlib.sha256((HERE / 'narrow.cu').read_bytes()).hexdigest(),
         'capture source digest mismatch')
    need(GOLD['normal'] == GOLD['low'], 'GB10 layouts disagree')
    with tempfile.TemporaryDirectory() as path:
        normal = replay(Path(path), flags, library, False)
        mutant = replay(Path(path), flags, library, True)
    for name, result in (('normal', normal), ('mutant', mutant)):
        for form in FORMS:
            need(result['columns'][form] == GOLD[name]['columns'][form], f'{name}: {form} mismatch')
        need(result == GOLD[name], f'{name}: panel mismatch')
    changed = [op for op in FORMS if normal['columns'][op] != mutant['columns'][op]]
    need(changed == ['cvt.rn.satfinite.relu.e4m3x2.f16x2'], changed)
    need(mutant['columns'][FORMS[1]] == normal['columns'][FORMS[0]],
         'removing ReLU must reproduce the plain E4M3 column')
    print('Four GB10 columns match on all 65,536 inputs. Only the mutated column changes.')


if __name__ == '__main__':
    main()
