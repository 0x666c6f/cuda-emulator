# SPDX-License-Identifier: Apache-2.0
"""Replay register-addressed kernel parameter loads from a relocated installation."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools")]

import forms
import inline_ptx
INVALID = {
    'entry store': 'st.param::entry.b32 [%1], %0;',
    'func load': 'ld.param::func.b32 %0, [%1];',
    'acquire load': 'ld.acquire.cta.param::entry.b32 %0, [%1];',
    'oversized vector': 'ld.param::entry.v4.b64 {%2, %3, %4, %5}, [%1];',
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def expected(ops, fault=None):
    memory = bytes((137 + 13 * i + i // 4 + 37 * (i // 16)) % 256 for i in range(384))
    output = bytearray()
    for slot, op in enumerate(ops):
        width, count = forms.layout(op)
        signed = op.rsplit('.', 1)[1].startswith('s')
        for row in range(forms.ROWS):
            start = 16 * ((7 * slot + 5 * row + (slot == fault)) % 24)
            raw = memory[start:start + width * count]
            if width < 4:
                raw = b''.join(int.from_bytes(raw[i:i + width], 'little', signed=signed)
                               .to_bytes(4, 'little', signed=signed)
                               for i in range(0, len(raw), width))
            output.extend(raw.ljust(forms.RECORD, b'\0'))
    return bytes(output)


def compare(actual, reference, ops, label):
    assert len(actual) == len(reference), (label, len(actual), len(reference))
    if actual != reference:
        index = next(i for i, (a, b) in enumerate(zip(actual, reference)) if a != b)
        slot, row = divmod(index // forms.RECORD, forms.ROWS)
        raise AssertionError(f'{label}: {ops[slot]}, lane {row}, byte {index % forms.RECORD}')


def reject():
    for case, statement in INVALID.items():
        src = (f'void f(unsigned r, unsigned long a, unsigned long b) {{ {inline_ptx.MARKER} '
               f'("{statement}" : "+r"(r), "+l"(a), "+l"(b) : "l"(a), "l"(a), "l"(a)); }}')
        try:
            inline_ptx.translate(src, strict=True)
        except inline_ptx.Refuse as exc:
            assert statement.split()[0] in str(exc), exc
        else:
            raise AssertionError(case)


def reject_native(ptxas):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'probe.ptx'
        for statement in INVALID.values():
            names = ('word', 'addr', 'r2', 'r3', 'r4', 'r5')
            for i, name in enumerate(names):
                statement = statement.replace(f'%{i}', name)
            path.write_text(
                '.version 9.5\n.target sm_121a\n.address_size 64\n'
                '.visible .entry probe(.param .align 16 .b8 buf[64]) {\n'
                '.reg .u32 word; .reg .u64 addr,r2,r3,r4,r5;\n'
                f'mov.u64 addr, buf;\nmov.u32 word, 1;\n{statement}\nret;\n}}\n')
            proc = subprocess.run([ptxas, '-arch=sm_121a', path, '-o', path.with_suffix('.cubin')],
                                  capture_output=True, text=True, timeout=20)
            assert proc.returncode and 'line 8; error' in proc.stderr, proc.stderr
    print(f'{len(INVALID)} malformed statements rejected by sm_121a ptxas')


def replay(build, config, compiler):
    ops = list(forms.opcodes())
    meta = json.loads((HERE / 'per_form_map.json').read_text())
    assert meta['slot_order'] == ops and len(ops) == len(set(ops))
    assert digest((HERE / 'run.cu').read_bytes()) == meta['source_sha256']
    golden = (HERE / 'gb10_golden.bin').read_bytes()
    assert len(golden) == meta['bytes'] and digest(golden) == meta['sha256']
    compare(golden, expected(ops), ops, 'independent oracle')

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / 'stage', work / 'relocated package'
        subprocess.run(['cmake', '--install', build, '--config', config, '--prefix', stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob('lib*/libcuda_emulator_sim.a'))
        headers = list(package.rglob('cuda_builtins.h'))
        assert len(archives) == len(headers) == 1
        include = headers[0].parent

        assert set(ops) == inline_ptx.ENTRY_PARAM_LD.keys()
        reject()
        asm = work / 'forms.inc'
        forms.generate(asm)
        assert digest(asm.read_bytes()) == meta['generated_sha256']
        raw = subprocess.check_output(
            [compiler, '-x', 'c++', '-E', '-P', '-std=c++20', '-DCUDA_EMULATOR_TRANSLATE_PTX',
             f'-I{include}', f'-I{include / "include"}', f'-I{work}', HERE / 'run.cu'],
            text=True, timeout=60)
        low, report = inline_ptx.translate(raw, strict=True)
        names = Counter(ops)
        names['ld.param::entry.v2.b64'] += 1  # runtime-trap instruction
        assert {k: v for k, v in report['lowered'].items() if k in names} == names
        assert not report['refused'], report['refused']
        cpp, exe, path = (work / f for f in ('lowered.ii', 'replay', 'out.bin'))
        cpp.write_text(low)
        subprocess.run([compiler, '-std=c++20', '-O2', cpp, archives[0], '-pthread', '-o', exe],
                       check=True, timeout=120)
        for order in ('ascending', 'descending', 'seeded:7'):
            subprocess.run([exe, path], check=True, timeout=20,
                           env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order})
            compare(path.read_bytes(), golden, ops, order)
        for number, reason in enumerate((b'misaligned',) + (b'outside an entry parameter binding',) * 3, 1):
            proc = subprocess.run([exe, path, f'trap{number}'], capture_output=True, timeout=20)
            assert proc.returncode == -signal.SIGABRT and reason in proc.stderr, proc.stderr
        for number, slot in enumerate((0, len(ops) - 1), 1):
            subprocess.run([exe, path, f'fault{number}'], check=True, timeout=20)
            wrong = expected(ops, slot)
            assert wrong != golden
            compare(path.read_bytes(), wrong, ops, f'wrong address {number}')
    print(f'{len(ops)} forms matched {len(golden):,} raw GB10 bytes, three block orders, '
          f'{len(INVALID)} refusals, four traps and two wrong-address controls')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.argv[1] == '--ptxas':
        reject_native(sys.argv[2])
    else:
        replay(*sys.argv[1:])
