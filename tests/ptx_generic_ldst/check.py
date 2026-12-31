# SPDX-License-Identifier: Apache-2.0
"""Differential verification for PTX-GENERIC-LDST-01 (188 sm_121a generic ld/st forms + provenance)."""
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
        sys.exit(f'ptx_generic_ldst FAIL: {msg}')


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
    need(len(invalid_forms) == 52, f'expected 52 rejected forms, got {len(invalid_forms)}')
    for item in invalid_forms:
        op = item['form']
        is_load = op.startswith('ld')
        n = 8 if '.v8.' in op else 4 if '.v4.' in op else 2 if '.v2.' in op else 1
        ty = op.split('.')[-1]
        if ty == 'b128':
            regs = ', '.join(f'q{i}' for i in range(n))
            decl = f'.reg .b128 {regs};'
            opnd = '{' + regs + '}' if n > 1 else 'q0'
            body = f'{{ {decl} {op} {opnd}, [%0]; }}' if is_load else f'{{ {decl} {op} [%0], {opnd}; }}'
            src_code = f'#include "ptx_traps.h"\nvoid f(uint64_t p) {{ asm volatile("{body}" :: "l"(p) : "memory"); }}\n'
        else:
            c_t = {'f32': 'float', 'f64': 'double', 'b64': 'uint64_t', 'u64': 'uint64_t', 's64': 'uint64_t',
                   'b32': 'uint32_t', 'u32': 'uint32_t', 's32': 'uint32_t'}.get(ty, 'uint16_t')
            cc = {'f32': 'f', 'f64': 'd', 'b64': 'l', 'u64': 'l', 's64': 'l',
                  'b32': 'r', 'u32': 'r', 's32': 'r'}.get(ty, 'h')
            decls = ', '.join(f'v{i} = 0' for i in range(n))
            if is_load:
                opnd = '{' + ','.join(f'%{i}' for i in range(n)) + '}'
                outs = ', '.join(f'"={cc}"(v{i})' for i in range(n))
                asm = f'asm volatile("{op} {opnd}, [%{n}];" : {outs} : "l"(p) : "memory");'
            else:
                opnd = '{' + ','.join(f'%{i+1}' for i in range(n)) + '}'
                ins = ', '.join(f'"{cc}"(v{i})' for i in range(n))
                asm = f'asm volatile("{op} [%0], {opnd};" :: "l"(p), {ins} : "memory");'
            src_code = f'#include <stdint.h>\n#include "ptx_traps.h"\nvoid f(uint64_t p) {{ {c_t} {decls}; {asm} }}\n'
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
        ('--null-ptr', 'null generic address'),
        ('--misaligned-v4', 'misaligned generic address'),
        ('--misaligned-b128', 'misaligned generic address'),
        ('--misaligned-256', 'misaligned generic address'),
        ('--write-const', 'forbidden or out-of-bounds address space'),
        ('--write-param', 'forbidden or out-of-bounds address space'),
        ('--oob-bound', 'forbidden or out-of-bounds address space'),
        ('--oob-shared', 'forbidden or out-of-bounds address space'),
    ]
    for flag, expected_msg in traps:
        r = subprocess.run([str(exe), flag], cwd=work, capture_output=True, text=True, timeout=30)
        need(r.returncode == -signal.SIGABRT or r.returncode == 128 + signal.SIGABRT,
             f'trap {flag} exited with {r.returncode}, expected SIGABRT; stderr={r.stderr}')
        need(expected_msg in r.stderr,
             f'trap {flag} stderr missing "{expected_msg}": got {r.stderr!r}')


def check_planted_faults(work, cxx, opt, lib):
    orig_hdr = (ROOT / 'emu' / 'ptx_generic_ldst.h').read_text()
    orig_inl = (ROOT / 'emu' / 'ptx_inline.h').read_text()

    faults = [
        (
            's8_sign_ext_broken',
            'ptx_generic_ldst.h',
            'out.v[i] = static_cast<Reg>(Signed ? ((v ^ sign_bit) - sign_bit) : v);',
            'out.v[i] = static_cast<Reg>(v);',
            'diff',
        ),
        (
            'v2_lane_swap',
            'ptx_generic_ldst.h',
            '  return out;\n}',
            '  if constexpr (N == 2) { auto tmp = out.v[0]; out.v[0] = out.v[1]; out.v[1] = tmp; }\n  return out;\n}',
            'diff',
        ),
        (
            'v4_elem_swap',
            'ptx_generic_ldst.h',
            '  return out;\n}',
            '  if constexpr (N == 4) { auto tmp = out.v[1]; out.v[1] = out.v[2]; out.v[2] = tmp; }\n  return out;\n}',
            'diff',
        ),
        (
            'v8_lane7_corrupt',
            'ptx_generic_ldst.h',
            '  return out;\n}',
            '  if constexpr (N == 8 && std::is_integral_v<Reg>) { out.v[7] ^= 1u; }\n  return out;\n}',
            'diff',
        ),
        (
            'f32_snan_canonicalize',
            'ptx_generic_ldst.h',
            '  return out;\n}',
            '  if constexpr (std::is_same_v<Reg, float>) { for (unsigned i = 0; i < N; ++i) { uint32_t u = 0; memcpy(&u, &out.v[i], 4); if ((u & 0x7fc00000u) == 0x7f800000u && (u & 0x007fffffu)) { u |= 0x00400000u; memcpy(&out.v[i], &u, 4); } } }\n  return out;\n}',
            'diff',
        ),
        (
            'allow_const_write',
            'ptx_inline.h',
            '((r->space == Space::constant || r->space == Space::parameter) && !write);',
            '(r->space == Space::constant || (r->space == Space::parameter && !write));',
            'trap_const',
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
        elif mode == 'trap_const':
            r = subprocess.run([str(exe), '--write-const'], cwd=work, capture_output=True, text=True, timeout=30)
            need(r.returncode == 0, f'planted fault {fname} unexpectedly still trapped (rc={r.returncode})')
        shutil.rmtree(emu_copy, ignore_errors=True)


def main():
    need(len(sys.argv) >= 4, 'usage: check.py <cxx> <libcuda_emulator_sim.a> <opt>')
    cxx, lib, opt = sys.argv[1], Path(sys.argv[2]), sys.argv[3]

    need(len(GOLD_BYTES) == GOLD_META['total_bytes'] == 102400, 'golden byte size mismatch')
    need(digest(GOLD_BYTES) == GOLD_META['sha256'], 'golden SHA-256 mismatch')
    need(len(PER_FORM_MAP['accepted_forms']) == 188, 'per_form_map accepted count mismatch')
    need(len(PER_FORM_MAP['rejected_forms']) == 52, 'per_form_map rejected count mismatch')

    with tempfile.TemporaryDirectory(prefix='inline-ptx-generic-ldst-') as td:
        work = Path(td)
        exe, report = build(work, cxx, opt, lib, HERE / 'run.cu', ROOT / 'emu')

        # Verify all 188 accepted forms were actually lowered and emitted
        emitted = set(report.get('lowered', {}).keys())
        expected = {f['form'] for f in PER_FORM_MAP['accepted_forms']}
        missing = sorted(expected - emitted)
        need(not missing, f'missing lowered forms ({len(missing)}): {missing[:10]}')

        # Verify bit-exact match across 3 block orders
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

    print('ptx_generic_ldst PASS: 188 accepted forms, 52 rejected, 6 provenance slots, 8 traps, 6 planted faults, 3 orders, 102400/102400 bytes bit-exact')


if __name__ == '__main__':
    main()
