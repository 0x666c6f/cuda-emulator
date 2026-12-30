# SPDX-License-Identifier: Apache-2.0
"""Replay all 56 sm_121a PTX ISA 9.5 Section 9.7.2 carry-chain forms against GB10, with cross-lane isolation, negative controls, and fail-closed checks."""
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
    ('addc.cc.u32 -> add.cc.u32 (drop carry-in)', 'addc.cc.u32 %1', 'add.cc.u32 %1'),
    ('subc.cc.u64 -> sub.cc.u64 (drop borrow-in)', 'subc.cc.u64 %1', 'sub.cc.u64 %1'),
    ('madc.hi.s64 -> madc.hi.u64 (signedness)', 'madc.hi.s64 %3', 'madc.hi.u64 %3'),
    ('madc.hi.s16 -> madc.hi.u16 (16-bit hi widening)', 'madc.hi.s16 %1', 'madc.hi.u16 %1'),
    ('mixed add.cc -> subc swapped to addc', 'add.cc.u32 %0, %2, %3; subc.u32 %1, %4, %5;', 'add.cc.u32 %0, %2, %3; addc.u32 %1, %4, %5;'),
    ('cross-lane carry isolation parity flipped', 'const uint32_t iso_a = (lane & 1u) ? 0xFFFFFFFFu : 0x00000001u;',
     'const uint32_t iso_a = (lane & 1u) ? 0x00000001u : 0xFFFFFFFFu;'),
]

REJECTED_16BIT_CC = [
    'add.cc.u16', 'add.cc.s16', 'addc.cc.u16', 'addc.cc.s16',
    'sub.cc.u16', 'sub.cc.s16', 'subc.cc.u16', 'subc.cc.s16',
    'mad.lo.cc.u16', 'mad.lo.cc.s16', 'mad.hi.cc.u16', 'mad.hi.cc.s16',
    'madc.lo.cc.u16', 'madc.lo.cc.s16', 'madc.hi.cc.u16', 'madc.hi.cc.s16',
]

UNINIT_CONSUMERS = [
    ('addc.u32', '%0, %1, %2', '"=r"(d)', '"r"(a), "r"(b)'),
    ('addc.cc.u32', '%0, %1, %2', '"=r"(d)', '"r"(a), "r"(b)'),
    ('subc.u64', '%0, %1, %2', '"=l"(d)', '"l"(a), "l"(b)'),
    ('subc.cc.s32', '%0, %1, %2', '"=r"(d)', '"r"(a), "r"(b)'),
    ('madc.lo.u32', '%0, %1, %2, %3', '"=r"(d)', '"r"(a), "r"(b), "r"(c)'),
    ('madc.hi.s16', '%0, %1, %2, %3', '"=h"(d)', '"h"(a), "h"(b), "h"(c)'),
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


def check_syntax():
    # All 16 .cc.{u16,s16} forms rejected by ptxas sm_121a must fail closed.
    for op in REJECTED_16BIT_CC:
        is_mad = op.startswith('mad')
        args = '%0, %1, %2, %3' if is_mad else '%0, %1, %2'
        ins = '"h"(a), "h"(b), "h"(c)' if is_mad else '"h"(a), "h"(b)'
        stmt = f'cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile("{op} {args};" : "=h"(d) : {ins});'
        code, report = ptx.translate(stmt)
        need(not report['lowered'] and report['refused'] == {op: 1}, (op, report))
        need('unsupported PTX ' + op in code, (op, code))
        try:
            ptx.translate(stmt, strict=True)
        except ptx.Refuse:
            pass
        else:
            need(False, f'strict mode failed to reject {op}')

    # Consumers without a prior .cc producer in the same asm block must fail closed.
    for op, args, outs, ins in UNINIT_CONSUMERS:
        stmt = f'cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile("{op} {args};" : {outs} : {ins});'
        code, report = ptx.translate(stmt)
        need(not report['lowered'] and report['refused'] == {op: 1}, (op, report))
        try:
            ptx.translate(stmt, strict=True)
        except ptx.Refuse as exc:
            need('without prior .cc producer' in str(exc), (op, exc))
        else:
            need(False, f'strict mode failed to reject uninitialized consumer {op}')


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))
    check_syntax()
    with tempfile.TemporaryDirectory(prefix='ptx-int-carry-') as td:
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

    print(f'ptx_int_carry: 56/56 opcodes bit-exact with GB10 ({GOLD["bytes"]} B, {GOLD["sha256"][:16]}), '
          f'{len(FAULTS)}/{len(FAULTS)} faults caught, {len(REJECTED_16BIT_CC)}/16 invalid .cc.16 forms rejected, '
          f'{len(UNINIT_CONSUMERS)}/{len(UNINIT_CONSUMERS)} uninit-CC consumers rejected')


if __name__ == '__main__':
    main()
