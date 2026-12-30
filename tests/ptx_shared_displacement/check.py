#!/usr/bin/env python3
"""Replay individual shared-memory displacement operands against GB10."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(HERE), str(ROOT / 'tools')]
import forms
import inline_ptx

RECORD = struct.Struct('<6Q')
LANES = 8
INVALID = ('base-16', 'base+word', 'base+1.5', 'base+08')
PATTERNS = {
    4: (0, 0x80000000, 0x80000001, 0x7f800000,
        0xff800000, 0x7f800125, 0xffc00234, 0x7f7fffff),
    8: (0, 0x8000000000000000, 0x8000000000000001, 0x7ff0000000000000,
        0xfff0000000000000, 0x7ff0000000000125, 0xfff8000000000234, 0x7fefffffffffffff),
}


def sample(width, index):
    if width in PATTERNS:
        return PATTERNS[width][index % 8]
    return (73 * index + 0x81) ^ (index << 9)


def narrow(value, width):
    return value & ((1 << (width * 8)) - 1)


def expected(rows):
    for gid in range(LANES):
        for slot, (op, _, _, _, count, field) in enumerate(rows):
            width = int(field[1:]) // 8
            lane_width, elements = (8, 2) if width == 16 else (width, count)
            if op.startswith('ld'):
                loaded = []
                for i in range(elements):
                    value = narrow(sample(lane_width, slot + gid + i + 3), lane_width)
                    if field.startswith('s') and lane_width < 4 and value >> (lane_width * 8 - 1):
                        value |= (1 << 32) - (1 << (lane_width * 8))
                    loaded.append(value)
                yield RECORD.pack(*(loaded + [0] * (6 - elements)))
            else:
                window = bytearray((19 * j + 31 * gid + 7 * slot + 0x25) % 256
                                   for j in range(RECORD.size))
                for i in range(16 // lane_width):
                    off = 16 + i * lane_width
                    index = slot + gid + i + (0 if i < elements else 3)
                    word = narrow(sample(lane_width, index), lane_width)
                    window[off:off + lane_width] = word.to_bytes(lane_width, 'little')
                yield bytes(window)


def compare(got, wanted, rows, label):
    if got == wanted:
        return
    assert len(got) == len(wanted), (label, len(got), len(wanted))
    for index in range(LANES * len(rows)):
        first = index * RECORD.size
        actual = got[first:first + RECORD.size]
        ref = wanted[first:first + RECORD.size]
        if actual != ref:
            gid, slot = divmod(index, len(rows))
            raise AssertionError(f'{label}, lane {gid}, slot {slot} {rows[slot]}: {actual.hex()} != {ref.hex()}')


def check_invalid(ptxas=None):
    refused = []
    with tempfile.TemporaryDirectory() as tmp:
        input_ptx = Path(tmp) / 'invalid.ptx'
        for operand in INVALID:
            for width in (32, 64):
                constraint = 'r' if width == 32 else 'l'
                for op in ('ld.volatile.shared::cta.u32', 'st.shared.u32'):
                    token = operand.replace('base', '%1' if op.startswith('ld') else '%0')
                    decl = 'unsigned' if width == 32 else 'unsigned long long'
                    asm = (f'"{op} %0, [{token}];" : "=r"(word) : "{constraint}"(base), "r"(word)' if op.startswith('ld')
                           else f'"{op} [{token}], %1;" :: "{constraint}"(base), "r"(word)')
                    src = f'void bad({decl} base, unsigned word) {{ {inline_ptx.MARKER} ({asm}); }}'
                    try:
                        inline_ptx.translate(src, strict=True)
                    except inline_ptx.Refuse as exc:
                        assert 'expected a shared address register or register plus' in str(exc), exc
                    else:
                        raise AssertionError(f'accepted invalid operand {operand} for {op}')
                    if ptxas:
                        args = f'word, [{operand}]' if op.startswith('ld') else f'[{operand}], word'
                        input_ptx.write_text(
                            '.version 9.5\n.target sm_121a\n.address_size 64\n'
                            f'.visible .entry invalid(.param .u{width} pointer) {{\n'
                            f'  .reg .u{width} base; .reg .u32 word;\n'
                            f'  ld.param.u{width} base, [pointer];\n  mov.u32 word, 1;\n  {op} {args};\n  ret;\n}}\n'
                        )
                        proc = subprocess.run([ptxas, '-arch=sm_121a', str(input_ptx),
                                               '-o', str(input_ptx.with_suffix('.cubin'))],
                                              capture_output=True, text=True)
                        assert proc.returncode and ('Parsing error' in proc.stderr or
                                                    'Integer constant expression expected' in proc.stderr), proc.stderr
                    refused.append([op, width, operand])
    return refused


def compile_fixture(compiler, lib, opt, work, header_root, rows):
    generated = work / 'generated.inc'
    forms.generate(generated)
    # The CUDA fixture names the checked-out emu/ path. The installed
    # package flattens it, so give the relocated headers that same prefix.
    if not (header_root / 'emu').is_dir():
        (work / 'emu').symlink_to(header_root)
        header_root = work
    raw = subprocess.check_output([
        compiler, '-E', '-P', '-x', 'c++', '-std=c++20', '-DCUDA_EMULATOR_TRANSLATE_PTX',
        f'-I{header_root}', f'-I{header_root / "emu"}', f'-I{header_root / "emu/include"}', f'-I{work}',
        '-include', str(header_root / 'emu/ptx_traps.h'),
        '-include', str(header_root / 'emu/cuda_builtins.h'), str(HERE / 'run.cu'),
    ], text=True)
    lowered, report = inline_ptx.translate(raw, strict=True)
    counts = Counter(row[0] for row in rows)
    counts['ld.shared::cta.v4.b32'] += 1  # the separate trap entry point
    assert {op: count for op, count in report['lowered'].items() if op in counts} == counts
    assert not report['refused'], report['refused']
    cpp = work / 'fixture.ii'
    exe = work / 'fixture'
    cpp.write_text(lowered)
    subprocess.run([compiler, '-x', 'c++-cpp-output', '-std=c++20', f'-O{opt}', str(cpp),
                    '-x', 'none', lib, '-pthread', '-o', str(exe)], check=True)
    return exe, hashlib.sha256(generated.read_bytes()).hexdigest()


def replay(compiler, lib, opt, header_root):
    rows = list(forms.forms())
    assert len(rows) == 1248
    assert {row[0] for row in rows} == set(inline_ptx.SHARED_LDST)
    provenance = json.loads((HERE / 'per_form_map.json').read_text())
    assert [[*row[:3]] for row in rows] == provenance['ptxas_accepted_executed_slot_order']
    assert check_invalid() == provenance['ptxas_refused']
    assert hashlib.sha256((HERE / 'run.cu').read_bytes()).hexdigest() == provenance['run_cu_sha256']
    golden = (HERE / 'gb10_golden.bin').read_bytes()
    assert len(golden) == LANES * len(rows) * RECORD.size == provenance['golden']['bytes']
    assert hashlib.sha256(golden).hexdigest() == provenance['golden']['sha256']
    compare(golden, b''.join(expected(rows)), rows, 'independent value and guard oracle')

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        exe, generated_hash = compile_fixture(compiler, lib, opt, work, header_root, rows)
        assert generated_hash == provenance['generated_asm_sha256']
        output = work / 'out.bin'
        for order in ('ascending', 'descending', 'seeded:7'):
            subprocess.run([exe, output], check=True, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order})
            compare(output.read_bytes(), golden, rows, order)
        subprocess.run([exe, output, 'host'], check=True)
        compare(output.read_bytes(), golden, rows, 'host-style shared addresses')

        for control, message in enumerate(('misaligned shared address', 'displaced access outside CTA',
                                          'number that is no place'), start=1):
            proc = subprocess.run([exe, output, f'trap{control}'], capture_output=True, text=True)
            assert proc.returncode == -signal.SIGABRT and message in proc.stderr, proc.stderr

        for slot, (control, _) in forms.FAULTS.items():
            subprocess.run([exe, output, f'fault{control}'], check=True)
            changed = output.read_bytes()
            assert len(changed) == len(golden)
            actual = {i for i in range(LANES * len(rows))
                      if RECORD.unpack_from(changed, i * RECORD.size) != RECORD.unpack_from(golden, i * RECORD.size)}
            assert actual == {gid * len(rows) + slot for gid in range(LANES)}, (control, actual)
    print(f'{len(rows)} shared displacement operands match {len(golden):,} GB10 bytes, '
          'including guards, three block orders, host addresses, three faults and three traps')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.argv[1] == '--ptxas':
        print(json.dumps(check_invalid(sys.argv[2])))
    else:
        replay(*sys.argv[1:4], Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT)
