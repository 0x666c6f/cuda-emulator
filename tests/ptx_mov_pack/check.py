# SPDX-License-Identifier: Apache-2.0
"""Replay all 26 sm_121a PTX ISA 9.5 Section 9.7.8 scalar mov & vector pack/unpack forms against GB10, with planted faults and fail-closed controls."""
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
    ('mov.b32 pack lane order swapped', '"mov.b32 %0, {%1, %2};" : "=r"(out.r32[9])', '"mov.b32 %0, {%2, %1};" : "=r"(out.r32[9])'),
    ('mov.b64 2x32 pack lane order swapped', '"mov.b64 %0, {%1, %2};" : "=l"(out.r64[6])', '"mov.b64 %0, {%2, %1};" : "=l"(out.r64[6])'),
    ('mov.b64 4x16 unpack lane order swapped', '"mov.b64 {%0, %1, %2, %3}, %4;"', '"mov.b64 {%3, %2, %1, %0}, %4;"'),
    ('mov.b16 pack lane order swapped', 'mov.b16 %0, {a, b};', 'mov.b16 %0, {b, a};'),
    ('mov.pred polarity inverted', 'selp.u32 %0, 1, 0, q;', 'selp.u32 %0, 0, 1, q;'),
]

INVALID_FORMS = [
    ('mov.b32 %0, {%1, %2, %3, %4};', '"=r"(d)', '"h"(a), "h"(b), "h"(c), "h"(e)'),
    ('mov.u32 %0, {%1, %2};', '"=r"(d)', '"h"(a), "h"(b)'),
    ('mov.b32 {%0, %0}, %1;', '"=h"(a)', '"r"(s)'),
    ('mov.b64 %0, {%1, %2, %3};', '"=l"(d)', '"h"(a), "h"(b), "h"(c)'),
    ('mov.b32 %0, %1;', '"=l"(d)', '"r"(s)'),
    ('mov.b32 {%0, %1}, {%2, %3};', '"=h"(a), "=h"(b)', '"h"(c), "h"(e)'),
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


def check_invalid():
    for body, outs, ins in INVALID_FORMS:
        stmt = f'cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile("{body}" : {outs} : {ins});'
        code, report = ptx.translate(stmt)
        need(not report['lowered'] and report['refused'], (body, report))
        try:
            ptx.translate(stmt, strict=True)
        except ptx.Refuse:
            pass
        else:
            need(False, f'strict mode failed to reject invalid {body}')


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))
    check_invalid()
    with tempfile.TemporaryDirectory(prefix='ptx-mov-pack-') as td:
        work = Path(td)
        raw = work / 'raw.ii'
        subprocess.run([
            *FLAGS, '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX',
            '-I', str(ROOT / 'emu'), '-I', str(ROOT / 'emu/include'),
            '-x', 'c++', str(HERE / 'replay.cu'), '-o', str(raw),
        ], check=True, timeout=220)
        raw_src = raw.read_text()

        exe, _ = build(work, 'good', raw_src)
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

    print(f'ptx_mov_pack: 26/26 forms bit-exact with GB10 ({GOLD["bytes"]} B, {GOLD["sha256"][:16]}), '
          f'{len(FAULTS)}/{len(FAULTS)} faults caught, {len(INVALID_FORMS)}/{len(INVALID_FORMS)} invalid forms rejected')


if __name__ == '__main__':
    main()
