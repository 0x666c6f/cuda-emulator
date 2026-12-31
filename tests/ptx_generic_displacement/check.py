"""Compare the executed address matrix with raw GB10 and byte-level oracles."""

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
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / 'tools')]
import forms
import inline_ptx

ROWS, RECORD = 8, 96
INVALID = (('base-17', 64), ('base+word', 64), ('base+1.5', 64), ('base+17', 32))


def invalid(ptxas=None):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'bad.ptx'
        for op in ('ld', 'st'):
            mnemonic = op + '.b32'
            for operand, bits in INVALID + (('base+2147483648', 64),):
                address = operand.replace('base', '%1')
                args = f'%0, [{address}]' if op == 'ld' else f'[{address}], %0'
                kind = 'r' if bits == 32 else 'l'
                declaration = f': "=r"(r) : "{kind}"(a)' if op == 'ld' else f':: "r"(r), "{kind}"(a)'
                src = (f'void f(unsigned r,unsigned long a) {{ {inline_ptx.MARKER} '
                       f'("{mnemonic} {args};" {declaration}); }}')
                try:
                    inline_ptx.translate(src, strict=True)
                except inline_ptx.Refuse as exc:
                    assert mnemonic in str(exc), exc
                else:
                    raise AssertionError((mnemonic, operand, bits))
                if ptxas and (operand, bits) in INVALID:
                    args = f'word,[{operand}]' if op == 'ld' else f'[{operand}],word'
                    path.write_text(
                        '.version 9.5\n.target sm_121a\n.address_size 64\n'
                        f'.visible .entry invalid(.param .u{bits} ptr) {{\n'
                        f'.reg .u{bits} base; .reg .u32 word;\nld.param.u{bits} base,[ptr];\n'
                        f'mov.u32 word, 1;\n{mnemonic} {args};\nret;\n}}\n'
                    )
                    proc = subprocess.run([ptxas, '-arch=sm_121a', path, '-o', path.with_suffix('.cubin')],
                                          capture_output=True, text=True)
                    reasons = ('Parsing error', 'Integer constant expression expected', '32-Bit ABI')
                    assert proc.returncode and any(reason in proc.stderr for reason in reasons), proc.stderr


def expected(cases, fault=None):
    output = bytearray()
    for slot, (op, _, _, _) in enumerate(cases):
        width, count = forms.layout(op)
        start = 64 if slot == fault else 32
        for row in range(ROWS):
            index = slot * ROWS + row
            data = bytearray((0x87 + 37 * index + 13 * i + (i >> 2)) % 256 for i in range(RECORD))
            if op.startswith('ld.'):
                registers = data[start:start + width * count]
                if width < 4:
                    signed = op.rsplit('.', 1)[1].startswith('s')
                    registers = b''.join(
                        int.from_bytes(registers[i:i + width], 'little', signed=signed).to_bytes(4, 'little', signed=signed)
                        for i in range(0, len(registers), width))
                output.extend(registers.ljust(RECORD, b'\0'))
            else:
                for i in range(count):
                    word = 0x7ff00000800000a5 ^ (row << 54) ^ (i << 41) ^ (slot * 317 + row * 29 + i * 97)
                    pos = start + i * width
                    data[pos:pos + width] = word.to_bytes(8, 'little')[:width]
                output.extend(data)
    return bytes(output)


def compare(actual, reference, label, cases):
    assert len(actual) == len(reference), (label, len(actual), len(reference))
    if actual != reference:
        index = next(i for i, (a, b) in enumerate(zip(actual, reference)) if a != b)
        slot, row = divmod(index // RECORD, ROWS)
        raise AssertionError(f'{label}: {cases[slot]}, row {row}, byte {index % RECORD}')


def build(compiler, opt, lib, include, work, cases, metadata):
    asm = work / 'forms.inc'
    forms.generate(asm)
    assert hashlib.sha256(asm.read_bytes()).hexdigest() == metadata['generated_sha256']
    assert hashlib.sha256((work / 'wide.inc').read_bytes()).hexdigest() == metadata['wide_sha256']
    raw = subprocess.check_output([
        compiler, '-x', 'c++', '-E', '-P', '-std=c++20', '-DCUDA_EMULATOR_TRANSLATE_PTX',
        f'-I{include}', f'-I{include / "include"}', f'-I{work}', str(HERE / 'run.cu')
    ], text=True)
    low, report = inline_ptx.translate(raw, strict=True)
    counted = Counter(op for op, _, _, _ in cases)
    counted['st.v4.b64'] += 1  # runtime-trap load
    assert {op: n for op, n in report['lowered'].items() if op in counted} == counted
    assert not report['refused'], report['refused']
    cpp, exe = work / 'lowered.ii', work / 'replay'
    cpp.write_text(low)
    subprocess.run([compiler, '-x', 'c++-cpp-output', '-std=c++20', f'-O{opt}', cpp,
                    '-x', 'none', lib, '-pthread', '-o', exe], check=True)
    return exe


def run(compiler, lib, opt, include):
    cases = forms.cases()
    assert set(inline_ptx.GENERIC_DISPLACED_OPS) == set(forms.opcodes())
    metadata = json.loads((HERE / 'per_form_map.json').read_text())
    assert metadata['slot_order'] == [[op, suffix, bits] for op, suffix, _, bits in cases]
    assert hashlib.sha256((HERE / 'run.cu').read_bytes()).hexdigest() == metadata['source_sha256']
    golden = (HERE / 'gb10_golden.bin').read_bytes()
    assert len(golden) == metadata['bytes'] == len(cases) * ROWS * RECORD
    assert hashlib.sha256(golden).hexdigest() == metadata['sha256']
    compare(golden, expected(cases), 'independent oracle', cases)
    invalid()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        exe = build(compiler, opt, lib, include, work, cases, metadata)
        path = work / 'out.bin'
        for order in ('ascending', 'descending', 'seeded:7'):
            subprocess.run([exe, path], check=True, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order})
            compare(path.read_bytes(), golden, order, cases)
        for number, reason in enumerate((b'misaligned', b'crosses a binding', b'read-only binding', b'requires global memory'), 1):
            proc = subprocess.run([exe, path, f'trap{number}'], capture_output=True)
            assert proc.returncode == -signal.SIGABRT and reason in proc.stderr, proc.stderr
        for number, fault in enumerate((0, len(cases) - 1), 1):
            subprocess.run([exe, path, f'fault{number}'], check=True)
            corrupted = expected(cases, fault)
            assert corrupted != golden
            compare(path.read_bytes(), corrupted, f'fault {number}', cases)
    print(f'{len(cases)} forms matched {len(golden):,} GB10 bytes, three orders, '
          'eight ptxas refusals, two extra translator refusals, four traps, two faults')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.argv[1] == '--ptxas':
        invalid(sys.argv[2])
        print('Eight malformed address forms rejected by ptxas and translator')
    else:
        run(*sys.argv[1:4], Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / 'emu')
