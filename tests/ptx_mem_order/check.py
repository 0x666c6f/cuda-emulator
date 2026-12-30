# SPDX-License-Identifier: Apache-2.0
"""Replay all 396 sm_121a PTX ISA 9.5 Section 9.7.8 memory-ordered ld/st forms against GB10, with planted faults, all 198 invalid-ordering rejections, and runtime traps."""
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
sys.path.insert(0, str(ROOT / 'tools'))
import inline_ptx as ptx

GOLD = json.loads((HERE / 'gb10.json').read_text())
CXX, LIB, OPT = sys.argv[1:4]
FLAGS = [CXX, '-std=c++17', '-O' + OPT, '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
         '-fno-strict-aliasing', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY',
         '-pthread', '-Wall', '-Wextra', '-Werror']

FAULTS = [
    ('cross-lane peer xor broken', 'sh_buf[tid ^ 1]', 'sh_buf[tid]'),
    ('global f32 NaN payload corrupted', '0x7FC00001u ^ 6u', '0x7FC00000u ^ 6u'),
    ('shared::cta f64 NaN payload corrupted', '0x7FF8000000000001ULL ^ 65ULL', '0x7FF8000000000000ULL ^ 65ULL'),
    ('release/acquire shared u64 handoff value swapped', '"r"(sh_addr), "l"(acc)', '"r"(sh_addr), "l"(seed)'),
    ('sys global s16 value shifted', 'uint16_t(seed + 145u)', 'uint16_t(seed + 146u)'),
]

TYPES = [
    ('b16', 'h'), ('u16', 'h'), ('s16', 'h'),
    ('b32', 'r'), ('u32', 'r'), ('s32', 'r'), ('f32', 'f'),
    ('b64', 'l'), ('u64', 'l'), ('s64', 'l'), ('f64', 'd'),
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


def check_rejected_198():
    count = 0
    for dirm, bad_sem in [('ld', 'release'), ('st', 'acquire')]:
        for scope in ('cta', 'gpu', 'sys'):
            for sp, ak in [('global', 'l'), ('shared', 'r'), ('shared::cta', 'r')]:
                for t, vk in TYPES:
                    count += 1
                    op = f'{dirm}.{bad_sem}.{scope}.{sp}.{t}'
                    if dirm == 'ld':
                        stmt = f'cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile("{op} %0, [%1];" : "={vk}"(v) : "{ak}"(a));'
                    else:
                        stmt = f'cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile("{op} [%0], %1;" :: "{ak}"(a), "{vk}"(v));'
                    code, report = ptx.translate(stmt)
                    need(not report['lowered'] and report['refused'] == {op: 1}, (op, report))
                    try:
                        ptx.translate(stmt, strict=True)
                    except ptx.Refuse:
                        pass
                    else:
                        need(False, f'strict mode failed to reject invalid {op}')
    need(count == 198, f'expected 198 invalid ordering forms, checked {count}')


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))
    check_rejected_198()
    with tempfile.TemporaryDirectory(prefix='ptx-mem-order-') as td:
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

        for flag, expect in [('--null-global', 'null global pointer'), ('--misaligned', 'misaligned address')]:
            res = subprocess.run([str(exe), flag], capture_output=True, text=True, timeout=30)
            need(res.returncode == -signal.SIGABRT and expect in res.stderr,
                 f'{flag}: rc={res.returncode}, stderr={res.stderr!r}')

        for idx, (label, old, new) in enumerate(FAULTS):
            f_exe, _ = build(work, f'fault_{idx}', raw_src, replace=(old, new))
            out = work / f'fault_{idx}.bin'
            subprocess.run([str(f_exe), str(out)], check=True, timeout=60)
            sha = hashlib.sha256(out.read_bytes()).hexdigest()
            need(sha != GOLD['sha256'], f'planted fault not detected: {label}')

    print(f'ptx_mem_order: 396/396 opcodes bit-exact with GB10 ({GOLD["bytes"]} B, {GOLD["sha256"][:16]}), '
          f'{len(FAULTS)}/{len(FAULTS)} faults caught, 198/198 invalid orderings rejected, 2/2 runtime traps caught')


if __name__ == '__main__':
    main()
