# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 vector pack results, with an independent byte-layout oracle."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROW = struct.Struct('<8Q')
FORMS = ('b16_mixed', 'b32_mixed', 'b64_mixed', 'b64_4_mixed',
         'b16_literals', 'b32_literals', 'b64_literals', 'b64_4_literals')
ROWS = 65536
INVALID = {
    '-257,+010': '0f80000000,0f00000000',
    '0f00000001,0f7fc12345': '1,0f7fc12345',
    '%1,0b10,0777,-257': '%0,0b10,0777,-257',
}


def panel(raw, mutant=False):
    if len(raw) != ROWS * ROW.size:
        raise ValueError('wrong pack panel size')
    columns = [hashlib.sha256() for _ in FORMS]
    for i, actual in enumerate(ROW.iter_unpack(raw)):
        h = (i * 40503 + 197) & 65535
        byte = h & 255
        word = ((i << 16) | h) ^ 0x7f800000
        expected = (
            (byte << 8) | 0x80 if mutant else 0x8000 | byte,
            0xffff0000 | h, 0x8000000000000000 | word,
            0xfeff01ff00020000 | h, 0x08ff, 0x23450000,
            0x7fc1234500000001, 0xffff00020000ffff,
        )
        if actual != expected:
            cols = [f'{name}: got {a:#x}, want {b:#x}' for name, a, b in zip(FORMS, actual, expected) if a != b]
            raise ValueError(f'row {i}: ' + ', '.join(cols))
        for col, value in zip(columns, actual):
            col.update(struct.pack('<Q', value))
    return {'panel': hashlib.sha256(raw).hexdigest(),
            'columns': dict(zip(FORMS, (col.hexdigest() for col in columns)))}


def run(work, *cmd):
    subprocess.run(cmd, cwd=work, check=True, timeout=120)


def main():
    cc, library, opt = sys.argv[1:]
    gold = json.loads((HERE / 'gb10.json').read_text())
    source = HERE / 'pack.cu'
    if gold['source'] != hashlib.sha256(source.read_bytes()).hexdigest():
        sys.exit('capture source digest mismatch')
    flags = [cc, '-O' + opt, '-std=c++17', '-U_FORTIFY_SOURCE',
             '-fno-extern-tls-init', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread',
             '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        raw, out, report = (work / f for f in ('raw.ii', 'out.ii', 'report.json'))
        translate = (sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py', raw,
                     '-o', out, '--strict', '--report', report)
        panels = []
        for name, options in (('normal', []), ('mutant', ['-DMUTANT'])):
            run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX',
                *options, source, '-o', raw)
            run(work, *translate)
            expected = {'lowered': {'mov.b16': 3, 'mov.b32': 2, 'mov.b64': 4}, 'refused': {}}
            if json.loads(report.read_text()) != expected:
                sys.exit(report.read_text())
            run(work, *flags, out, library, '-o', work / 'pack')
            run(work, work / 'pack')
            packed = (work / 'pairs.bin').read_bytes()
            if panel(packed, name == 'mutant') != gold[name]:
                sys.exit(f'{name} differs from the GB10 digests')
            panels.append(packed)
            if name == 'normal':
                text = raw.read_text()
                for before, after in INVALID.items():
                    if text.count(before) != 1:
                        sys.exit(f'could not introduce invalid operand {after}')
                    raw.write_text(text.replace(before, after))
                    result = subprocess.run(translate, cwd=work, capture_output=True, text=True, timeout=120)
                    width = 16 if before == '-257,+010' else 64
                    if result.returncode != 1 or f'unsupported PTX mov.b{width}:' not in result.stderr:
                        sys.exit(f'expected strict refusal for {after}: {result.stderr}')
        diffs = sum(a[0] != b[0] for a, b in zip(*(ROW.iter_unpack(p) for p in panels)))
        if diffs != gold['mutated_rows'] or diffs != ROWS - 256:
            sys.exit(f'wrong changed-row count: {diffs}')
    print(f'Eight pack columns match GB10 and the layout oracle. {diffs:,} planted lane reversals detected.')


if __name__ == '__main__':
    main()
