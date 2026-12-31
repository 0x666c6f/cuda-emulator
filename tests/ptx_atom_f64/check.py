# SPDX-License-Identifier: Apache-2.0
"""Differential verification for PTX-ATOM-F64-01 (114 sm_121a global/shared atom/red .add.f64 forms)."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOOL = ROOT / 'tools' / 'inline_ptx.py'
GOLD_META = json.loads((HERE / 'gb10.json').read_text())
GOLD_BYTES = (HERE / 'gb10_golden.bin').read_bytes()
PER_FORM_MAP = json.loads((HERE / 'per_form_map.json').read_text())

BASE_FLAGS = [
    '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE',
    '-fno-extern-tls-init', '-ffp-contract=off',
    '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread',
    '-DCUDA_EMULATOR_TRANSLATE_PTX',
]


def need(ok, msg):
    if not ok:
        sys.exit(f'ptx_atom_f64 FAIL: {msg}')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(work, cxx, opt, lib, src, emu_dir, name='run_cpu'):
    ii = work / f'{name}.ii'
    lowered = work / f'{name}.lowered.ii'
    report = work / f'{name}.json'
    exe = work / name
    inc = ['-I', str(emu_dir), '-I', str(ROOT / 'emu' / 'include')]
    subprocess.run([cxx, *BASE_FLAGS, f'-O{opt}', *inc, '-E', '-P', '-x', 'c++', str(src), '-o', str(ii)],
                   check=True, cwd=work, timeout=120)
    subprocess.run([sys.executable, '-IB', str(TOOL), '-o', str(lowered), '--report', str(report),
                    '--strict', str(ii)], check=True, cwd=work, timeout=120)
    subprocess.run([cxx, '-std=c++17', f'-O{opt}', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE',
                    '-fno-extern-tls-init', '-ffp-contract=off', '-pthread',
                    '-x', 'c++-cpp-output', str(lowered), '-x', 'none', str(lib), '-o', str(exe)],
                   check=True, cwd=work, timeout=120)
    return exe, json.loads(report.read_text())


def check_invalid_forms(work, cxx):
    invalid_forms = PER_FORM_MAP['rejected_forms']
    need(len(invalid_forms) == 48, f'expected 48 rejected forms, got {len(invalid_forms)}')
    for item in invalid_forms:
        op = item['form']
        shared = '.shared' in op
        addr_c = 'r' if shared else 'l'
        addr_t = 'uint32_t' if shared else 'uint64_t'
        if op.startswith('red.'):
            asm = f'asm volatile("{op} [%0], %1;" :: "{addr_c}"(p), "d"(v) : "memory");'
            src_code = f'#include <stdint.h>\n#include "ptx_traps.h"\nvoid f({addr_t} p) {{ double v=1.0; {asm} }}\n'
        else:
            asm = f'asm volatile("{op} %0, [%1], %2;" : "=d"(o) : "{addr_c}"(p), "d"(v) : "memory");'
            src_code = f'#include <stdint.h>\n#include "ptx_traps.h"\nvoid f({addr_t} p) {{ double o=0.0, v=1.0; {asm} }}\n'
        cu = work / 'inv.cu'
        ii = work / 'inv.ii'
        cu.write_text(src_code)
        subprocess.run([cxx, '-std=c++17', '-DCUDA_EMU_CORE_TYPES_ONLY', '-DCUDA_EMULATOR_TRANSLATE_PTX',
                        '-I', str(ROOT / 'emu'), '-I', str(ROOT / 'emu' / 'include'),
                        '-E', '-P', '-x', 'c++', str(cu), '-o', str(ii)], check=True, cwd=work, timeout=60)
        r = subprocess.run([sys.executable, '-IB', str(TOOL), '-o', str(work / 'inv.out.ii'),
                            '--strict', str(ii)], cwd=work, capture_output=True, text=True, timeout=60)
        need(r.returncode != 0, f'invalid form {op} was NOT rejected fail-closed')


def check_traps(work, exe):
    traps = [
        ('--null-global', 'null address'),
        ('--misaligned-global', 'misaligned address'),
        ('--misaligned-shared', 'misaligned address'),
        ('--oob-shared', 'outside shared memory'),
        ('--global-on-shared', 'shared address passed to global atomic'),
        ('--global-on-const', 'forbidden or out-of-bounds address space'),
    ]
    for flag, expected_msg in traps:
        r = subprocess.run([str(exe), flag], cwd=work, capture_output=True, text=True, timeout=30)
        need(r.returncode == -signal.SIGABRT or r.returncode == 128 + signal.SIGABRT,
             f'trap {flag} exited with {r.returncode}, expected SIGABRT; stderr={r.stderr}')
        need(expected_msg in r.stderr,
             f'trap {flag} stderr missing "{expected_msg}": got {r.stderr!r}')


def check_planted_faults(work, cxx, opt, lib):
    faults = [
        (
            'fresh_nan_sign_flipped',
            'ptx_atom_f64.h',
            'next_bits = 0xfff8000000000000ULL;',
            'next_bits = 0x7ff8000000000000ULL;',
            'diff',
        ),
        (
            'nan_payload_clobbered',
            'ptx_atom_f64.h',
            'next_bits = old_bits | 0x0008000000000000ULL;',
            'next_bits = 0xfff8000000000000ULL;',
            'diff',
        ),
        (
            'f64_sub_instead_of_add',
            'ptx_atom_f64.h',
            'double next_d = old_d + arg1;',
            'double next_d = old_d - arg1;',
            'diff',
        ),
        (
            'f64_return_new_instead_of_old',
            'ptx_atom_f64.h',
            '      return old_d;',
            '      return next_d;',
            'diff',
        ),
        (
            'allow_global_on_shared',
            'ptx_atom_f64.h',
            '        ::emu::stop("ptx global atom/red f64: shared address passed to global atomic");',
            '        (void)sm_hi;',
            'trap_global_on_shared',
        ),
    ]

    for fname, target_file, old, new, mode in faults:
        emu_copy = work / f'emu_{fname}'
        shutil.copytree(ROOT / 'emu', emu_copy)
        p = emu_copy / target_file
        txt = p.read_text()
        need(old in txt, f'planted fault {fname} target snippet not found in {target_file}')
        p.write_text(txt.replace(old, new, 1))
        exe, _ = build(work, cxx, opt, lib, HERE / 'run.cu', emu_copy, name=f'fault_{fname}')
        if mode == 'diff':
            out_file = work / f'fault_{fname}.bin'
            subprocess.run([str(exe), str(out_file)], check=True, cwd=work, timeout=60)
            need(out_file.read_bytes() != GOLD_BYTES, f'planted fault {fname} was NOT detected')
        elif mode == 'trap_global_on_shared':
            r = subprocess.run([str(exe), '--global-on-shared'], cwd=work, capture_output=True, text=True, timeout=30)
            need(r.returncode == 0, f'planted fault {fname} unexpectedly still trapped (rc={r.returncode})')
        shutil.rmtree(emu_copy, ignore_errors=True)


def main():
    need(len(sys.argv) >= 4, 'usage: check.py <cxx> <libcuda_emulator_sim.a> <opt>')
    cxx, lib, opt = sys.argv[1], Path(sys.argv[2]), sys.argv[3]

    need(len(GOLD_BYTES) == GOLD_META['total_bytes'] == 61440, 'golden byte size mismatch')
    need(digest(GOLD_BYTES) == GOLD_META['sha256'], 'golden SHA-256 mismatch')
    need(len(PER_FORM_MAP['accepted_forms']) == 114, 'per_form_map accepted count mismatch')
    need(len(PER_FORM_MAP['rejected_forms']) == 48, 'per_form_map rejected count mismatch')

    with tempfile.TemporaryDirectory(prefix='inline-ptx-atom-f64-') as td:
        work = Path(td)
        exe, report = build(work, cxx, opt, lib, HERE / 'run.cu', ROOT / 'emu')

        emitted = set(report.get('lowered', {}).keys())
        expected = {f['form'] for f in PER_FORM_MAP['accepted_forms']}
        missing = sorted(expected - emitted)
        need(not missing, f'missing lowered forms ({len(missing)}): {missing[:10]}')

        for idx, order in enumerate(('ascending', 'descending', 'seeded:7')):
            out_file = work / f'cpu_order_{idx}.bin'
            env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order)
            subprocess.run([str(exe), str(out_file)], check=True, cwd=work, env=env, timeout=60)
            got = out_file.read_bytes()
            need(len(got) == len(GOLD_BYTES), f'order {order}: size {len(got)} != {len(GOLD_BYTES)}')
            need(got == GOLD_BYTES, f'order {order}: SHA {digest(got)} != golden {GOLD_META["sha256"]}')

        check_invalid_forms(work, cxx)
        check_traps(work, exe)
        check_planted_faults(work, cxx, opt, lib)

    print('ptx_atom_f64 PASS: 114 accepted forms, 48 rejected, 6 contended/handoff slots, 6 traps, 5 planted faults, 3 orders, 61440/61440 bytes bit-exact')


if __name__ == '__main__':
    main()
