# SPDX-License-Identifier: Apache-2.0
"""Differential verification for PTX-ATOM-GENERIC-CAS16-01 (94 sm_121a generic atom/red + cas.b16 forms)."""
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
        sys.exit(f'ptx_atom_generic FAIL: {msg}')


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
    need(len(invalid_forms) == 56, f'expected 56 rejected forms, got {len(invalid_forms)}')
    for item in invalid_forms:
        op = item['form']
        if 'cas' in op and op.endswith('.b16'):
            addr_c = 'r' if '.shared' in op else 'l'
            addr_t = 'uint32_t' if '.shared' in op else 'uint64_t'
            src_code = (
                f'#include <stdint.h>\n#include "ptx_traps.h"\n'
                f'void f({addr_t} p) {{ uint16_t o=0, c=0, v=1; '
                f'asm volatile("{op} %0, [%1], %2, %3;" : "=h"(o) : "{addr_c}"(p), "h"(c), "h"(v) : "memory"); }}\n'
            )
        elif op.startswith('red.'):
            src_code = (
                f'#include <stdint.h>\n#include "ptx_traps.h"\n'
                f'void f(uint64_t p) {{ uint64_t v=1; '
                f'asm volatile("{op} [%0], %1;" :: "l"(p), "l"(v) : "memory"); }}\n'
            )
        else:
            src_code = (
                f'#include <stdint.h>\n#include "ptx_traps.h"\n'
                f'void f(uint64_t p) {{ uint64_t o=0, v=1; '
                f'asm volatile("{op} %0, [%1], %2;" : "=l"(o) : "l"(p), "l"(v) : "memory"); }}\n'
            )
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
        ('--null-ptr', 'null address'),
        ('--misaligned-32', 'misaligned address'),
        ('--misaligned-16', 'misaligned address'),
        ('--atom-local', 'forbidden or out-of-bounds address space'),
        ('--atom-const', 'forbidden or out-of-bounds address space'),
        ('--cas16-shared', 'forbidden or out-of-bounds address space'),
        ('--oob-shared', 'forbidden or out-of-bounds address space'),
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
            'signed_min_broken',
            'ptx_atom_generic.h',
            'next = (static_cast<S>(arg1) < static_cast<S>(old)) ? arg1 : old;',
            'next = (arg1 < old) ? arg1 : old;',
            'diff',
        ),
        (
            'inc_wrap_broken',
            'ptx_atom_generic.h',
            'next = (old >= arg1) ? T(0) : T(old + 1);',
            'next = T(old + 1);',
            'diff',
        ),
        (
            'dec_wrap_broken',
            'ptx_atom_generic.h',
            'next = (old == 0 || old > arg1) ? arg1 : T(old - 1);',
            'next = T(old - 1);',
            'diff',
        ),
        (
            'cas_as_unconditional_exch',
            'ptx_atom_generic.h',
            '    __atomic_compare_exchange_n(ptr, &expected, arg2, false, mo, fail_mo);\n    return expected;',
            '    (void)expected;\n    return __atomic_exchange_n(ptr, arg2, mo);',
            'diff',
        ),
        (
            'f64_add_broken',
            'ptx_atom_generic.h',
            'double next_d = old_d + arg1;',
            'double next_d = old_d - arg1;',
            'diff',
        ),
        (
            'allow_cas16_shared',
            'ptx_inline.h',
            'if (!allow_shared) return false;',
            'if (!allow_shared) { /* planted fault: allow shared */ }',
            'trap_cas16_shared',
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
        elif mode == 'trap_cas16_shared':
            r = subprocess.run([str(exe), '--cas16-shared'], cwd=work, capture_output=True, text=True, timeout=30)
            need(r.returncode == 0, f'planted fault {fname} unexpectedly still trapped (rc={r.returncode})')
        shutil.rmtree(emu_copy, ignore_errors=True)


def main():
    need(len(sys.argv) >= 4, 'usage: check.py <cxx> <libcuda_emulator_sim.a> <opt>')
    cxx, lib, opt = sys.argv[1], Path(sys.argv[2]), sys.argv[3]

    need(len(GOLD_BYTES) == GOLD_META['total_bytes'] == 52224, 'golden byte size mismatch')
    need(digest(GOLD_BYTES) == GOLD_META['sha256'], 'golden SHA-256 mismatch')
    need(len(PER_FORM_MAP['accepted_forms']) == 94, 'per_form_map accepted count mismatch')
    need(len(PER_FORM_MAP['rejected_forms']) == 56, 'per_form_map rejected count mismatch')

    with tempfile.TemporaryDirectory(prefix='inline-ptx-atom-generic-') as td:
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

    print('ptx_atom_generic PASS: 94 accepted forms, 56 rejected, 8 contended/provenance slots, 7 traps, 6 planted faults, 3 orders, 52224/52224 bytes bit-exact')


if __name__ == '__main__':
    main()
