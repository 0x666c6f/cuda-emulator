# SPDX-License-Identifier: Apache-2.0
"""Replay all 102 sm_121a PTX ISA 9.5 Section 9.7.9 integer-to-integer cvt[.sat] forms against GB10, with planted controls and all 26 redundant-.sat rejections."""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import inline_ptx as ptx

GOLD = json.loads((HERE / 'gb10.json').read_text())
CXX, LIB, OPT = sys.argv[1:4]
FLAGS = [CXX, '-std=c++17', '-O' + OPT, '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
         '-fno-strict-aliasing', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY',
         '-pthread', '-Wall', '-Wextra', '-Werror']

FAULTS = [
    ('cvt.sat.u8.s32 -> cvt.u8.s32', 'cvt.sat.u8.s32 t, %1;', 'cvt.u8.s32 t, %1;'),
    ('cvt.sat.s16.u64 -> cvt.s16.u64', 'cvt.sat.s16.u64 %0, %1;', 'cvt.s16.u64 %0, %1;'),
    ('cvt.sat.u32.s64 -> cvt.u32.s64', 'cvt.sat.u32.s64 %0, %1;', 'cvt.u32.s64 %0, %1;'),
    ('cvt.s64.s8 -> cvt.s64.u8', 'cvt.s64.s8 %0, t;', 'cvt.s64.u8 %0, t;'),
    ('cvt.s64.s16 -> cvt.s64.u16', 'cvt.s64.s16 %0, %1;', 'cvt.s64.u16 %0, %1;'),
    ('cvt.sat.s32.u32 -> cvt.s32.u32', 'cvt.sat.s32.u32 %0, %1;', 'cvt.s32.u32 %0, %1;'),
]

TYPES = [
    ('u8',  'b', 0, (1 << 8) - 1),
    ('s8',  'b', -(1 << 7), (1 << 7) - 1),
    ('u16', 'h', 0, (1 << 16) - 1),
    ('s16', 'h', -(1 << 15), (1 << 15) - 1),
    ('u32', 'r', 0, (1 << 32) - 1),
    ('s32', 'r', -(1 << 31), (1 << 31) - 1),
    ('u64', 'l', 0, (1 << 64) - 1),
    ('s64', 'l', -(1 << 63), (1 << 63) - 1),
]


def need(cond, msg):
    if not cond:
        raise SystemExit(str(msg))


def build(work, tag, raw_src, replace=None):
    src = raw_src
    if replace is not None:
        old, new = replace
        need(src.count(old) == 1, f'expected exactly one occurrence of {old!r}, got {src.count(old)}')
        src = src.replace(old, new, 1)
    lowered, report = ptx.translate(src, strict=True)
    need(not report['refused'], f'refused opcodes: {report["refused"]}')
    low = work / f'{tag}.ii'
    exe = work / f'{tag}.exe'
    low.write_text(lowered)
    subprocess.run([*FLAGS, '-Wno-type-limits', str(low), LIB, '-o', str(exe)], check=True, timeout=220)
    return exe, report


def check_rejected_26():
    count = 0
    for dt, dk, dmin, dmax in TYPES:
        for st, sk, smin, smax in TYPES:
            if not (dmin <= smin and dmax >= smax):
                continue
            count += 1
            op = f'cvt.sat.{dt}.{st}'
            if dk != 'b' and sk != 'b':
                stmt = f'cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile("{op} %0, %1;" : "={dk}"(d) : "{sk}"(s));'
            elif dk == 'b' and sk == 'b':
                stmt = f'cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile("{{ .reg .b8 s; .reg .b8 d; cvt.u8.u32 s, %1; {op} d, s; cvt.u32.u8 %0, d; }}" : "=r"(d) : "r"(s));'
            else:
                stmt = f'cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile("{{ .reg .b8 t; cvt.u8.u32 t, %1; {op} %0, t; }}" : "={dk}"(d) : "r"(s));'
            code, report = ptx.translate(stmt)
            need(not report['lowered'] and report['refused'] == {op: 1}, (op, report))
            need('unsupported PTX ' + op in code, (op, code))
            try:
                ptx.translate(stmt, strict=True)
            except ptx.Refuse:
                pass
            else:
                need(False, f'strict mode failed to reject redundant {op}')
    need(count == 26, f'expected 26 redundant .sat forms, checked {count}')


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))
    check_rejected_26()
    with tempfile.TemporaryDirectory(prefix='ptx-cvt-int-') as td:
        work = Path(td)
        raw = work / 'raw.ii'
        subprocess.run([
            *FLAGS, '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX',
            '-I', str(ROOT / 'emu'), '-I', str(ROOT / 'emu/include'),
            '-x', 'c++', str(HERE / 'replay.cu'), '-o', str(raw),
        ], check=True, timeout=220)
        raw_src = raw.read_text()

        exe, report = build(work, 'good', raw_src)
        need(len(report['lowered']) == GOLD['opcodes'],
             f'expected {GOLD["opcodes"]} lowered opcodes, got {len(report["lowered"])}')

        for order in ('ascending', 'descending', 'seeded:3'):
            out = work / f'out_{order}.bin'
            subprocess.run([str(exe), str(out)], check=True, timeout=60,
                           env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order})
            data = out.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            need(len(data) == GOLD['bytes'] and sha == GOLD['sha256'],
                 f'{order}: got ({len(data)}, {sha}), expected ({GOLD["bytes"]}, {GOLD["sha256"]})')

        for idx, (label, old, new) in enumerate(FAULTS):
            f_exe, _ = build(work, f'fault_{idx}', raw_src, replace=(old, new))
            out = work / f'fault_{idx}.bin'
            subprocess.run([str(f_exe), str(out)], check=True, timeout=60)
            sha = hashlib.sha256(out.read_bytes()).hexdigest()
            need(sha != GOLD['sha256'], f'planted fault not detected: {label}')

    print(f'ptx_cvt_int: 102/102 opcodes bit-exact with GB10 ({GOLD["bytes"]} B, {GOLD["sha256"][:16]}), '
          f'{len(FAULTS)}/{len(FAULTS)} faults caught, 26/26 redundant .sat forms rejected')


if __name__ == '__main__':
    main()
