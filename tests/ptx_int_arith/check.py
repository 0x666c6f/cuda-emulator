# SPDX-License-Identifier: Apache-2.0
"""Replay all 90 sm_121a PTX ISA 9.5 Section 9.7.1 integer arithmetic forms against GB10, with negative and fail-closed controls."""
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
ADD_SAT_U32_PTX = """.version 9.5
.target {target}
.address_size 64
.visible .entry k(.param .u64 o, .param .u32 a, .param .u32 b)
{{
  .reg .b32 %r<4>;
  .reg .b64 %rd<3>;
  ld.param.u64 %rd1, [o];
  ld.param.u32 %r1, [a];
  ld.param.u32 %r2, [b];
  add.sat.u32 %r3, %r1, %r2;
  cvta.to.global.u64 %rd2, %rd1;
  st.global.u32 [%rd2], %r3;
  ret;
}}
"""


def check_ptxas(ptxas):
    """Compiler control: add.sat.u32 assembles for sm_121a and is refused for generic sm_121."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix='ptx-int-arith-ptxas-') as td:
        results = {}
        for target in ('sm_121a', 'sm_121'):
            src = Path(td) / f'{target}.ptx'
            src.write_text(ADD_SAT_U32_PTX.format(target=target))
            results[target] = subprocess.run([ptxas, f'-arch={target}', str(src), '-o', str(Path(td) / f'{target}.cubin')],
                                             capture_output=True, text=True, timeout=60)
        need(results['sm_121a'].returncode == 0, ('sm_121a refused add.sat.u32', results['sm_121a'].stderr))
        bad = results['sm_121']
        need(bad.returncode != 0 and "Feature 'add.sat' not supported on .target 'sm_121'" in bad.stderr,
             ('generic sm_121 accepted add.sat.u32', bad.returncode, bad.stderr))
    print('add.sat.u32 assembles for sm_121a and is refused for generic sm_121')


PTXAS_MODE = sys.argv[1:2] == ['--ptxas']
CXX, LIB, OPT = ('c++', '', '0') if PTXAS_MODE else sys.argv[1:4]
FLAGS = [CXX, '-std=c++17', '-O' + OPT, '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
         '-fno-strict-aliasing', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY',
         '-pthread', '-Wall', '-Wextra', '-Werror']

FAULTS = [
    ('add.sat.s32 -> add.s32', 'add.sat.s32 %0', 'add.s32 %0'),
    ('mad.hi.sat.s32 -> mad.hi.s32', 'mad.hi.sat.s32 %0', 'mad.hi.s32 %0'),
    ('mul24.hi.s32 -> mul24.lo.s32', 'mul24.hi.s32 %0', 'mul24.lo.s32 %0'),
    ('min.relu.s32 -> min.s32', 'min.relu.s32 %0', 'min.s32 %0'),
    ('sad.s32 -> sad.u32', 'sad.s32 %0', 'sad.u32 %0'),
    ('rem.s32 -> rem.u32', 'rem.s32 %0', 'rem.u32 %0'),
]

REJECTED_FORMS = [
    ('mad.lo.sat.s32', '%0, %1, %2, %3', '"=r"(d)', '"r"(a), "r"(b), "r"(c)'),
    ('mad24.lo.sat.s32', '%0, %1, %2, %3', '"=r"(d)', '"r"(a), "r"(b), "r"(c)'),
    ('min.relu.s16', '%0, %1, %2', '"=h"(d)', '"h"(a), "h"(b)'),
    ('max.relu.s16', '%0, %1, %2', '"=h"(d)', '"h"(a), "h"(b)'),
    ('sad.u16', '%0, %1, %2, %3', '"=r"(d)', '"h"(a), "h"(b), "r"(c)'),
    ('sad.s16', '%0, %1, %2, %3', '"=r"(d)', '"h"(a), "h"(b), "r"(c)'),
    ('sad.u64', '%0, %1, %2, %3', '"=r"(d)', '"l"(a), "l"(b), "r"(c)'),
    ('sad.s64', '%0, %1, %2, %3', '"=r"(d)', '"l"(a), "l"(b), "r"(c)'),
    ('abs.u32', '%0, %1', '"=r"(d)', '"r"(a)'),
    ('neg.u32', '%0, %1', '"=r"(d)', '"r"(a)'),
    # add.sat.u32 is not here: it is valid for sm_121a (an sm_120f-family feature) and main lowers it
    # (#1166, #1245, both held to GB10). `check.py --ptxas PTXAS` keeps the compiler control: the same
    # statement assembles for sm_121a and is refused for generic sm_121.
    ('mul.wide.u64', '%0, %1, %2', '"=l"(d)', '"l"(a), "l"(b)'),
]


def need(cond, msg):
    if not cond:
        raise SystemExit(str(msg))


def build(work, tag, raw_src, replace=None):
    src = raw_src
    if replace is not None:
        old, new = replace
        need(src.count(old) == 1, f'expected exactly one occurrence of {old!r}')
        src = src.replace(old, new, 1)
    lowered, report = ptx.translate(src, strict=True)
    need(not report['refused'], f'refused opcodes: {report["refused"]}')
    low = work / f'{tag}.ii'
    exe = work / f'{tag}.exe'
    low.write_text(lowered)
    subprocess.run([*FLAGS, '-Wno-type-limits', str(low), LIB, '-o', str(exe)], check=True, timeout=220)
    return exe, report


def check_syntax():
    for op, args, outs, ins in REJECTED_FORMS:
        stmt = f'cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile("{op} {args};" : {outs} : {ins});'
        code, report = ptx.translate(stmt)
        need(not report['lowered'] and report['refused'] == {op: 1}, (op, report))
        need('unsupported PTX ' + op in code, (op, code))
        try:
            ptx.translate(stmt, strict=True)
        except ptx.Refuse:
            pass
        else:
            need(False, f'strict mode failed to reject {op}')


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))
    check_syntax()
    with tempfile.TemporaryDirectory(prefix='ptx-int-arith-') as td:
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

        for flag in ('--div-zero', '--rem-zero'):
            res = subprocess.run([str(exe), flag], capture_output=True, text=True, timeout=30)
            need(res.returncode == -signal.SIGABRT and 'integer division by zero' in res.stderr,
                 f'{flag}: rc={res.returncode}, stderr={res.stderr!r}')

        for idx, (label, old, new) in enumerate(FAULTS):
            f_exe, _ = build(work, f'fault_{idx}', raw_src, replace=(old, new))
            out = work / f'fault_{idx}.bin'
            subprocess.run([str(f_exe), str(out)], check=True, timeout=60)
            sha = hashlib.sha256(out.read_bytes()).hexdigest()
            need(sha != GOLD['sha256'], f'planted fault not detected: {label}')

    print(f'ptx_int_arith: 90/90 opcodes bit-exact with GB10 ({GOLD["bytes"]} B, {GOLD["sha256"][:16]}), '
          f'{len(FAULTS)}/{len(FAULTS)} faults caught, {len(REJECTED_FORMS)}/{len(REJECTED_FORMS)} invalid forms rejected, '
          f'2/2 div/rem-by-zero traps caught')


if __name__ == '__main__':
    if PTXAS_MODE:
        check_ptxas(sys.argv[2])
        sys.exit(0)
    main()
