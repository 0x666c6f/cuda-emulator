# SPDX-License-Identifier: Apache-2.0
"""Replay inline bit operations, native pairs, GB10 boundaries and negative controls."""
import hashlib
import json
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'tools'))
import generate
import inline_ptx as ptx

GOLD = json.loads((HERE / 'gb10.json').read_text())
CXX, LIB, OPT = sys.argv[1:4]
FLAGS = [CXX, '-std=c++17', '-O' + OPT, '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
         '-fno-strict-aliasing', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-Wall', '-Wextra', '-Werror']


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            value.update(chunk)
    return value.hexdigest()


def need(cond, message):
    if not cond:
        raise SystemExit(str(message))


def run(work, *argv):
    subprocess.run(argv, cwd=work, check=True, timeout=220)


def build(work, name, wrong=False):
    exe = work / (name + ('-wrong' if wrong else ''))
    raw = work / (name + '.raw.ii')
    out = work / (name + '.translated.ii')
    if not wrong:
        run(work, *FLAGS, '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', '-I', work, '-I', ROOT / 'emu',
            '-I', ROOT / 'emu/include', '-x', 'c++', HERE / (name + '.cu'), '-o', raw)
    src = raw.read_text()
    if wrong:
        # Keep inputs and truth data fixed. Damage exactly two field columns.
        for good, bad in [('prmt.b32 %0', 'prmt.b32.f4e %0'), ('dp2a.hi.s32.u32', 'dp2a.lo.s32.u32')]:
            need(src.count(good) == 1, 'cannot insert fault ' + good)
            src = src.replace(good, bad)
    lowered, report = ptx.translate(src, strict=True)
    need(not report['refused'], report)
    out.write_text(lowered)
    run(work, *FLAGS, '-Wno-type-limits', out, LIB, '-latomic', '-o', exe)
    return exe, set(report['lowered'])


def syntax():
    # A bad instruction must cancel the *whole* extended asm, even after a valid prefix.
    logic = '%0,%1,%2,%3,'
    rows = [
        ('bfe.s32', '%0,%1,0,256'), ('bfi.b32', '%0,%1,%2,0x100,1'),
        ('fns.b32', '%0,%1,32,1'), ('fns.b32', '%0,%1,1,-2147483649'),
        ('shl.u32', '%0,%1,%2'), ('shr.b64', '%0,%1,%2'),
        ('bfind.s16', '%0,%1'), ('bfind.u64', '%0,%1'), ('popc.b16', '%0,%1'),
        ('prmt.b32.clamp', '%0,%1,%2,%3'), ('szext.wrap.u64', '%0,%1,%2'),
        ('dp2a.s32.s32', '%0,%1,%2,%3'), ('dp4a.sat.s32.u32', '%0,%1,%2,%3'),
        ('shf.l.b32', '%0,%1,%2,%3'), ('bmsk.b32', '%0,%1,%2'),
        ('cnot.pred', 'q,p'), ('not.pred', 'p,p'), ('and.pred', 'q,p,q'),
        ('lop3.and.b32', '%0,%1,%2,%3,15,p'), ('lop3.or.b32', '%0|q,%1,%2,%3,15,p'),
        ('lop3.b32', '_|p,%1,%2,%3,0'), ('lop3.or.b32', '%0|q,%1,%2,%3,0,%2'),
        ('unknown.b32', '%0,%1')
    ]
    rows += [('lop3.b32', logic + x) for x in ('%2', '256', '0x100', '-1', '00', '0xF+0')]
    for op, args in rows:
        src = ('cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile('
               '"{ .reg .pred p; .reg .pred q; brev.b32 %0,%1; ' + op + ' ' + args +
               '; }" : "=r"(z) : "r"(a), "r"(b), "r"(c));')
        code, report = ptx.translate(src)
        need(not report['lowered'] and report['refused'] == {op: 1}, (op, args, report))
        need('unsupported PTX ' + op in code and 'bitops::' not in code, code)
        try:
            ptx.translate(src, strict=True)
        except ptx.Refuse as exc:
            need('unsupported PTX ' + op in str(exc), (op, exc))
        else:
            raise SystemExit('invalid template accepted')
    print(len(rows), 'named translation refusals and strict diagnostics')


def runtime(work):
    exe, _ = build(work, 'invalid')
    ops = ['bfi.b32', 'bfi.b64', 'bfe.s32', 'bfe.u32', 'bfe.s64', 'bfe.u64', 'fns.b32']
    for i in range(len(ops) * 2):
        p = subprocess.run([exe, str(i)], cwd=work, capture_output=True, timeout=30)
        need(p.returncode == -signal.SIGABRT and ops[i // 2].encode() in p.stderr, (i, p.returncode, p.stderr))
    print(len(ops) * 2, 'invalid position, length and base operations stopped')


def sweep():
    # Reconstruct the exhaustive GPU reduction for both offsets, without
    # claiming a second full enumeration on the CPU. offset.cu directly
    # replays the register, fixed register and immediate results on the CPU.
    import struct
    lines, steps = 1 << 17, 1 << 15
    packed = struct.Struct('<IIIIQ')
    reference = GOLD['sweep']
    block = bytearray(lines * packed.size)
    for i in range(lines):
        expected_sum = steps * i + steps * (steps - 1) // 2 * lines
        packed.pack_into(block, i * packed.size, 0, 0, steps, 0xffffffff, expected_sum)
    fingerprint = hashlib.sha256()
    for _ in range(32):
        fingerprint.update(block)
    need(reference == dict(sha256=fingerprint.hexdigest(), bytes=len(block) * 32,
                           addresses=lines * steps, bases=32), 'GB10 exhaustive offset projection changed')
    print('both offsets, all bases and masks, exact device reduction')


def positive(work):
    generate.generate(work)
    reached = set()
    for name in ('offset', 'fields', 'shorts'):
        exe, ops = build(work, name)
        reached |= ops
        run(work, exe)
    inventory = set(ptx.BIT_OPS) | set(ptx.LOP3)
    need(len(inventory) == 84 and inventory <= reached, ('missing GB10 observations', inventory - reached))
    for name, info in GOLD['files'].items():
        if name != 'out_of_domain':
            path = work / name
            need(path.stat().st_size == info['bytes'] and digest(path) == info['sha256'], 'GB10 differs ' + name)
    print(len(inventory), 'bit opcodes with identical inputs and output bytes')
    oracle = work / 'oracle'
    run(work, CXX, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-O2', '-I', work,
        HERE / 'oracle.cpp', '-o', oracle)
    run(work, oracle)
    original = work / 'fields.out'
    exe, _ = build(work, 'fields', wrong=True)
    run(work, exe)
    for name in ('fields.in', 'truths.in', 'truths.out'):
        need(digest(work / name) == GOLD['files'][name]['sha256'], 'fault changed ' + name)
    need(digest(original) != GOLD['files']['fields.out']['sha256'], 'fault escaped digest')
    # The independent oracle must find both faults and no unrelated damage.
    p = subprocess.run([oracle], cwd=work, capture_output=True, text=True, timeout=120)
    errors = {line.split()[0] for line in p.stdout.splitlines() if ' wrong ' in line and 'fields,' not in line}
    need(p.returncode == 1 and errors == {'prmt.b32', 'dp2a.hi.s32.u32'}, (p.returncode, p.stdout, p.stderr))
    print('both injected instruction faults detected', sorted(errors))


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    for name, expected in GOLD['sources'].items():
        need(digest(HERE / name) == expected, 'capture source changed ' + name)
    syntax()
    sweep()
    with tempfile.TemporaryDirectory(prefix='inline-ptx-bits-') as tmp:
        runtime(Path(tmp))
        positive(Path(tmp))
