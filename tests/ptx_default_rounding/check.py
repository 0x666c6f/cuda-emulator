# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 columns and prove both acceptance and rejection of mutations."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from digests import digests, OPS, ROWS

ROOT = HERE.parents[1]
GOLD = json.loads((HERE / 'gb10.json').read_text())
TOOL = ROOT / 'tools' / 'inline_ptx.py'


def need(ok, message):
    if not ok:
        sys.exit(message)


def run(work, *cmd, expected=None, output=None):
    if expected is not None:
        result = subprocess.run(cmd, cwd=work, text=True, capture_output=True, timeout=300)
        need(result.returncode == 1 and expected in result.stderr, result.stderr)
        return
    subprocess.run(cmd, check=True, cwd=work, timeout=300, stdout=output)


def build_and_replay(work, flags, library, mutant):
    include = work / 'forms.inc'
    with include.open('w') as stream:
        args = ['--mutate'] if mutant else []
        run(work, sys.executable, '-IB', HERE / 'forms.py', *args, output=stream)
    original = work / 'capture.raw.ii'
    lowered = work / 'capture.ii'
    report = work / 'report.json'
    run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX',
        '-I', work, HERE / 'capture.cu', '-o', original)
    command = [sys.executable, '-IB', TOOL, original, '-o', lowered, '--report', report]
    run(work, *command, '--strict', '--fmad-off')
    counts = dict.fromkeys(OPS, 1)
    counts['add.f32'] += 1
    counts['mul.f32'] += 1
    if mutant:
        counts['add.f32'] -= 1
        counts['sub.f32'] += 1
    actual = json.loads(report.read_text())
    need(actual == {'lowered': counts, 'refused': {}}, actual)
    exe = work / 'capture'
    run(work, *flags, lowered, library, '-o', exe)
    witness = subprocess.check_output([exe], cwd=work, text=True, timeout=300).strip()
    need(witness == GOLD['contraction']['fmad_off'], witness)
    bits = digests(work)
    if not mutant:
        # Without the declaration only the sums that CUB writes are lowered.
        run(work, *command, '--strict',
            expected='unsupported PTX add.ftz.f32: default rounding requires --fmad-off')
        run(work, *command)
        actual = json.loads(report.read_text())
        cub = {'add.f32', 'add.f64'}
        refused = {op: 1 for op in OPS if op not in cub}
        refused['mul.f32'] += 1
        need(actual == {'lowered': dict.fromkeys(cub, 1), 'refused': refused}, actual)
        src = original.read_text()
        wide = 'add.f64 %0, %1, %2;'
        narrow = 'add.f32 %0, %1, %2;'
        need(src.count(wide) == src.count(narrow) == 1, 'cannot introduce invalid opcodes')
        original.write_text(src.replace(wide, 'add.sat.f64 %0, %1, %2;'))
        run(work, *command, '--strict', '--fmad-off', expected='unsupported PTX add.sat.f64:')
        original.write_text(src.replace(narrow, 'add.f32 %0, %1;'))
        run(work, *command, '--strict', '--fmad-off',
            expected='unsupported PTX add.f32: wrong scalar operand count')
    return bits


def boundary(work, flags, library):
    """Products and sums across asm statements: with --fmad-off the emulator rounds each, as GB10 with --fmad=false."""
    original, lowered, report = work / 'boundary.raw.ii', work / 'boundary.ii', work / 'boundary.json'
    run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / 'boundary.cu', '-o', original)
    run(work, sys.executable, '-IB', TOOL, original, '-o', lowered, '--report', report, '--strict',
        expected='unsupported PTX mul.f32: default rounding requires --fmad-off')
    run(work, sys.executable, '-IB', TOOL, original, '-o', lowered, '--report', report, '--strict', '--fmad-off')
    actual = json.loads(report.read_text())
    need(actual == {'lowered': {'add.f32': 2, 'add.f64': 1, 'mul.f32': 2, 'add.rn.f32': 1, 'mul.rn.f32': 1},
                    'refused': {}}, actual)
    exe = work / 'boundary'
    run(work, *flags, lowered, library, '-o', exe)
    return subprocess.check_output([exe], cwd=work, text=True, timeout=300).strip()


def main():
    cc, library, opt = sys.argv[1:]
    flags = [cc, '-std=c++17', '-O' + opt, '-fno-strict-aliasing', '-U_FORTIFY_SOURCE',
             '-fno-extern-tls-init', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY',
             '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    for name, digest in GOLD['sources'].items():
        need(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    need(GOLD['normal'] == GOLD['low'] and GOLD['rows_per_form'] == ROWS,
         'device layouts disagree')
    need(len(set(GOLD['normal']['outputs'].values())) == len(OPS),
         'device columns must distinguish all supported forms')
    need(GOLD['contraction']['fmad_off'] != GOLD['contraction']['fmad_on'],
         'missing GB10 fusion counterexample')
    with tempfile.TemporaryDirectory() as path:
        work = Path(path)
        normal = build_and_replay(work, flags, library, False)
        mutant = build_and_replay(work, flags, library, True)
        across = boundary(work, flags, library)
    seen = GOLD['boundary']
    need(across == seen['fmad_off'] == seen['fmad_on_ptxas_O0'], across)
    fused, unfused = seen['fmad_on'].split()[1:], across.split()[1:]
    need([a != b for a, b in zip(fused, unfused)] == [True] * 4 + [False],
         'GB10 --fmad=true must fuse the four unqualified pairs and keep the explicit pair')
    for label, panel in (('normal', normal), ('mutant', mutant)):
        for field in ('input', 'panel'):
            need(panel[field] == GOLD[label][field], f'{label} GB10 {field} mismatch')
        for op in OPS:
            need(panel['outputs'][op] == GOLD[label]['outputs'][op],
                 f'{label} GB10 {op} mismatch')
    changed = [op for op in OPS if normal['outputs'][op] != mutant['outputs'][op]]
    need(normal['input'] == mutant['input'] and changed == ['add.f32'], changed)
    print(f'{len(OPS)} GB10 forms x {ROWS:,} rows match in both panels. '
          'Changing add.f32 to sub.f32 changes only its own column. '
          'Across asm statements the emulator matches GB10 with --fmad=false.')


if __name__ == '__main__':
    main()
