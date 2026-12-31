# SPDX-License-Identifier: Apache-2.0
"""Negative and legal controls for the relaxed PTX fixture."""
import signal
import struct
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def need(ok, what):
    if not ok:
        raise ValueError(what)


def check_binary(folder, program, cases):
    for n, note in cases.items():
        child = subprocess.run([program, str(n)], text=True, cwd=folder, capture_output=True, timeout=20)
        if note is None:
            need(not child.returncode and child.stdout.strip() == 'ok', (n, child))
        else:
            need(child.returncode == -signal.SIGABRT and all(token in child.stderr for token in note), (n, note, child))


def run(folder, build, unstable):
    src = HERE / 'invalid.cu'
    bad = 'atom.add.release.acquire.gpu.u32'
    program = build(src, False)
    check_binary(folder, program, {
        0: ('atom.or.relaxed.gpu.b32', 'a null or misaligned address'),
        1: ('atom.or.relaxed.gpu.b32', 'a null or misaligned address'),
        2: ('atom.or.relaxed.gpu.b32', 'outside the shared memory of the launch'), 3: None,
        4: ('atom.or.relaxed.gpu.b32', 'local memory'),
        5: ('st.relaxed.sys.b32', 'address binding'), 6: None,
        7: ('st.relaxed.cluster.b128', 'address binding'), 8: None, 9: None, 10: (bad,),
        11: ('red.and.relaxed.cta.b32', 'read-only weights'),
        13: ('ld.relaxed.sys.b128', 'read-only weights'),
        15: ('atom.cas.relaxed.cluster.b32', 'address binding'),
        16: ('atom.or.relaxed.gpu.b32', 'outside a running lane'),
    })
    path = folder / 'shared.bin'
    image = bytes([0x42]) * 16384
    need(len(unstable) == 37, 'NaN rail')
    quiet = 1 << 51
    for row, before, operand in unstable:
        for i, scope in enumerate(('cta', 'cluster', 'gpu', 'sys')):
            path.write_bytes(image)
            child = subprocess.run([program, str(i), str(row)], cwd=folder,
                                   text=True, capture_output=True, timeout=20)
            need(child.returncode == 0, (row, scope, child))
            word, old = (int(x, 16) for x in child.stdout.split())
            # GB10 at the default ptxas level keeps the old NaN; -Xptxas=-O0 keeps the operand's.
            need(old == before and word == before | quiet != operand | quiet, (row, scope, hex(word)))
            data = path.read_bytes()
            need(struct.unpack_from('<Q', data)[0] == word and data[8:8192] == data[8200:], 'neighbours changed')
    print('148 two-NaN shared sums give the default-level GB10 word, not the -O0 one, and keep their neighbours')
    # Atomics need CUDA_EMU_ATOMICS. Loads and stores do not, and the race check sees all of them.
    # A 16-byte load is a read-modify-write, so it stops on read-only weights in every build.
    weights = ('ld.relaxed.sys.b128', 'read-only weights')
    missing = 'requires CUDA_EMU_ATOMICS'
    check_binary(folder, build(src, False, '-DNO_ATOMICS'), {
        8: ('atom.add.relaxed.cta.s32', missing), 11: ('red.and.relaxed.cta.b32', missing),
        12: ('atom.cas.relaxed.gpu.b128', missing), 13: weights, 14: None})
    check_binary(folder, build(src, False, '-DCUDA_EMU_SHARED_RACES'), {
        8: None, 11: ('red.and.relaxed.cta.b32', 'read-only weights'), 12: None, 13: weights, 14: None})
    print('11 invalid and 4 legal invocations; without atomics 4 stops and a store, with the race check 2 stops and 3 updates')


def refuses(ptx):
    cases = []
    for scope in ('cta', 'cluster', 'gpu', 'sys'):
        for op, args in (
            ('atom.add.relaxed.' + scope + '.u32', '%0,[%1+4],%2'),
            ('atom.add.relaxed.' + scope + '.s32', '%0,[%1],%1'),
            ('atom.add.relaxed.' + scope + '.f64', '%0,[%1],%2'),
            ('atom.cas.relaxed.' + scope + '.b32', '%0,[%1],%2'),
            ('atom.cas.relaxed.' + scope + '.b32', '%0,[%2],%2,%3'),
            ('atom.exch.relaxed.' + scope + '.b32', '%0,%1,%2'),
            ('atom.max.relaxed.' + scope + '.s32', '%0,[%1],%0'),
            ('atom.min.relaxed.' + scope + '.u32', '%1,[%1],%2'),
            ('ld.relaxed.' + scope + '.b32', '%0,[%1],%3'),
            ('ld.relaxed.' + scope + '.b32', '%0,[%2]'),
            ('st.relaxed.' + scope + '.b32', '[%2],%0'),
            ('st.relaxed.' + scope + '.b64', '[%1],%2'),
            ('ld.mmio.relaxed.' + scope + '.b32', '%0,[%1]'),
            ('atom.add.relaxed.' + scope + '.s16', '%0,[%1],%2'),
            ('atom.add.relaxed.' + scope + '.b32', '%0,[%1],%2'),
            ('atom.add.relaxed.' + scope + '.v2.f32', '%0,[%1],%2'),
            ('atom.add.relaxed.' + scope + '.u32', '%0,[%1],%2,%3'),
        ):
            # Main lowers ld.mmio.relaxed.sys, the one scope of an MMIO load that ptxas accepts.
            if op != 'ld.mmio.relaxed.sys.b32':
                cases.append((op, args))
    cases += [('red.and.relaxed.cta.b32', args) for args in ('[%1],%2,%3', '[%1],%1', '%1,%2', '[%2],%2')]
    for opcode, args in cases:
        statement = ('cuda_emu_ptx_translation_required cuda_emu_ptx_asm("' + opcode + ' ' + args +
                     ';" : "=r"(out()) : "l"(where()),"r"(value()),"r"(change()) : "memory");')
        text, report = ptx.translate(statement)
        need(report['refused'] and opcode in text and 'unsupported PTX' in text and
             not any(op + '()' in text for op in ('out', 'where', 'value', 'change')), (statement, text))
        try:
            ptx.translate(statement, strict=True)
        except ptx.Refuse as exc:
            need(opcode in str(exc), (exc, opcode))
        else:
            raise ValueError('accepted ' + statement)
    print(len(cases), 'named translation errors checked twice')
