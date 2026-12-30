# SPDX-License-Identifier: Apache-2.0
"""Replay all 59 newly added sm_121a PTX ISA 9.5 special registers against GB10 (bit-exact deterministic regs + semantic invariants + planted faults + fail-closed controls)."""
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

# Must remain refused: Lane 5 EMU-PTX-SHARED-SIZES-01 reserved regs + out-of-range/wrong-width sregs.
REFUSED_SREGS = [
    ('mov.u32', '%%nsmid', '"=r"(x)'),
    ('mov.u32', '%%total_smem_size', '"=r"(x)'),
    ('mov.u32', '%%aggr_smem_size', '"=r"(x)'),
    ('mov.u32', '%%envreg32', '"=r"(x)'),
    ('mov.u32', '%%pm8', '"=r"(x)'),
    ('mov.u64', '%%pm8_64', '"=l"(x)'),
    ('mov.u32', '%%gridid', '"=r"(x)'),
    ('mov.u64', '%%warpid', '"=l"(x)'),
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


def check_refused():
    for op, reg, out in REFUSED_SREGS:
        stmt = f'cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile("{op} %0, {reg};" : {out});'
        code, report = ptx.translate(stmt)
        need(not report['lowered'] and report['refused'] == {op: 1}, (op, reg, report))
        try:
            ptx.translate(stmt, strict=True)
        except ptx.Refuse:
            pass
        else:
            need(False, f'strict mode failed to reject {op} {reg}')


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))
    check_refused()
    with tempfile.TemporaryDirectory(prefix='ptx-sreg-') as td:
        work = Path(td)
        raw = work / 'raw.ii'
        subprocess.run([
            *FLAGS, '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX',
            '-I', str(ROOT / 'emu'), '-I', str(ROOT / 'emu/include'),
            '-x', 'c++', str(HERE / 'replay.cu'), '-o', str(raw),
        ], check=True, timeout=220)
        raw_src = raw.read_text()

        exe, report = build(work, 'good', raw_src)
        need(report['lowered'].get('mov.u32', 0) == 49 and report['lowered'].get('mov.u64', 0) == 12, report)

        for order in ('ascending', 'descending', 'seeded:3'):
            det = work / f'det_{order}.bin'
            inv = work / f'inv_{order}.txt'
            subprocess.run([str(exe), str(det), str(inv)], check=True, timeout=60,
                           env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order})
            data = det.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            need(len(data) == GOLD['det_bytes'] and sha == GOLD['det_sha256'],
                 f'{order}: det ({len(data)}, {sha}) != ({GOLD["det_bytes"]}, {GOLD["det_sha256"]})')
            need(inv.read_text() == GOLD['invariants_line'], f'{order}: inv={inv.read_text()!r}')

        # Planted negative control 1: deterministic register corruption must change det.bin SHA-256
        f_det_exe, _ = build(work, 'fault_det', raw_src,
                             replace=('"mov.u32 %0, %%ntid.w;"', '"mov.u32 %0, %%nwarpid;"'))
        det_f, inv_f = work / 'det_f.bin', work / 'inv_f.txt'
        subprocess.run([str(f_det_exe), str(det_f), str(inv_f)], check=True, timeout=60)
        need(hashlib.sha256(det_f.read_bytes()).hexdigest() != GOLD['det_sha256'],
             'deterministic fault not detected')

        # Planted negative controls 2-5: invariant violations must fail exit code & flip invariant bit to 0
        inv_faults = [
            ('warpid uniformity', '"mov.u32 %0, %%warpid;"', '"mov.u32 %0, %%laneid;"', 'warpid=0'),
            ('smid CTA uniformity', '"mov.u32 %0, %%smid;"', '"mov.u32 %0, %%tid.x;"', 'smid=0'),
            ('gridid cross-launch increment', 'verify_invariants(h_inv1, h_inv2, argv[2])',
             'verify_invariants(h_inv1, h_inv1, argv[2])', 'gridid_inc=0'),
            ('globaltimer monotonicity', 'if (o.gt1 == 0 || o.gt2 < o.gt1)',
             'if (o.gt1 == 0 || o.gt2 >= o.gt1)', 'timer_mono=0'),
        ]
        for idx, (label, old, new, expected_fail) in enumerate(inv_faults):
            f_exe, _ = build(work, f'fault_inv_{idx}', raw_src, replace=(old, new))
            df, inf = work / f'df_{idx}.bin', work / f'inf_{idx}.txt'
            res = subprocess.run([str(f_exe), str(df), str(inf)], timeout=60)
            need(res.returncode != 0 and expected_fail in inf.read_text(),
                 f'invariant fault not caught ({label}): rc={res.returncode}, inv={inf.read_text()!r}')

    print(f'ptx_sreg: 21 deterministic regs bit-exact with GB10 ({GOLD["det_bytes"]} B, {GOLD["det_sha256"][:16]}), '
          f'38 invariant regs 7/7 invariants passed across 3 block orders, 5/5 planted faults caught, '
          f'{len(REFUSED_SREGS)}/{len(REFUSED_SREGS)} reserved/invalid sregs refused')


if __name__ == '__main__':
    main()
