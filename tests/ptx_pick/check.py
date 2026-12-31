# SPDX-License-Identifier: Apache-2.0
"""Replay register operations and CUDA reference controls against the same GB10 input."""
import hashlib
import json
from pathlib import Path
from struct import iter_unpack
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'tools'))
import generate
import header
import inline_ptx as ptx
import unsupported

GOLD = json.loads((HERE / 'gb10.json').read_text())
CXX, LIB, OPT = sys.argv[1:4]
FLAGS = [CXX, '-std=c++17', '-O' + OPT, '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
         '-fno-strict-aliasing', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY',
         '-pthread', '-Wall', '-Wextra', '-Werror']


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def need(cond, message):
    if not cond:
        raise SystemExit(str(message))


def run(work, *args):
    subprocess.run(args, cwd=work, timeout=180, check=True)


def build(work, source, native, *defines):
    raw = work / 'raw.ii'
    out = work / 'lowered.ii'
    exe = work / 'kernel'
    run(work, *FLAGS, '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', '-I', work, '-I', HERE,
        '-I', ROOT / 'emu', '-I', ROOT / 'emu/include', *(['-DPICK_NATIVE'] if native else []),
        *defines, '-x', 'c++', source, '-o', raw)
    code, report = ptx.translate(raw.read_text(), strict=True)
    need(not report['refused'], report)
    out.write_text(code)
    run(work, *FLAGS, '-Wno-type-limits', out, LIB, '-latomic', '-o', exe)
    run(work, exe)
    return report['lowered']


def match(work, names, faults=()):
    total = 0
    for name in names:
        ref = GOLD['files'][name]
        file = work / name
        need(file.stat().st_size == ref['bytes'], name)
        need((digest(file) != ref['sha256']) == (name in faults), name)
        total += ref['bytes']
    print(total, 'bytes including input, differing files:', list(faults))


def positive(work):
    for name, value in GOLD['sources'].items():
        need(digest(HERE / name) == value, name)
    generate.generate(work)
    calls = build(work, HERE / 'pick.cu', False)
    expected = set(ptx.MOVES) | set(ptx.SELECT) | set(ptx.integer_lanes()) | set(ptx.INTEGER_TESTS)
    need(len(expected) == 930 and not (ptx.INTEGER_LANES.keys() & ptx.SCALAR.keys()), 'inventory or duplicate route')
    # Calls are reported by canonical spelling (selp.s32 is selp.b32).
    spelled = {ptx.SPELLINGS.get(op, op) for op in expected}
    need(spelled | {'shfl.sync.bfly.b32'} == set(calls), sorted(set(calls) ^ spelled))
    print(len(expected), 'register instruction names plus the shuffle')
    match(work, GOLD['files'])
    oracle = work / 'oracle'
    run(work, *FLAGS, '-I', work, HERE / 'oracle.cpp', '-o', oracle)
    run(work, oracle)
    native = build(work, HERE / 'pick.cu', True)
    need(not native, native)
    match(work, GOLD['native'])


def local_headers(work, include):
    header.prepare(include, work)
    entry = work / 'header.cu'
    need(digest(entry) == GOLD['header'], 'unexpected CUDA header expansion')
    calls = build(work, entry, True)
    need('mov.b32' in calls and 'setp.eq.s16' in calls and 'min.s16x2.relu' in calls, calls)
    match(work, GOLD['native'])


def mutations(work):
    generate.generate(work)
    p = work / 'predicates.inc'
    t = p.read_text()
    old = 'selp.b32 %4,1,0,q'
    need(t.count(old) == 216, old)
    p.write_text(t.replace(old, 'selp.b32 %4,1,0,!p'))
    t = (HERE / 'pick.cu').read_text()
    old = 'mov.b64 %0,{%1,%2};'
    need(t.count(old) == 1, old)
    entry = work / 'wrong.cu'
    entry.write_text(t.replace(old, 'mov.b64 %0,{%2,%1};'))
    build(work, entry, False)
    match(work, GOLD['files'], ('compare.out', 'exchange.out'))
    result = subprocess.run([work / 'oracle'], cwd=work, timeout=90, capture_output=True)
    need(result.returncode == 1 and b'compare errors 14155776' in result.stdout and
         b'exchange row' in result.stderr, result)
    print('both deliberate changes detected by the independent oracle')


def local_names(work):
    # PTX declarations mask a special register of the same spelling.
    # Run both versions with the same compiler options. An uninitialized
    # local must never fall back to reading the system register.
    program = HERE / 'names.cu'
    need(digest(program) == '6abdfa4aad1bbc94baa89e2388af4201aa12a7a74f99c967b0971981879fa2e5', 'names source')
    for collision in (False, True):
        calls = build(work, program, False, *(['-DCOLLIDE'] if collision else []))
        need(calls == {'mov.u64': 16, 'setp.lt.u64': 8, 'selp.u64': 16}, calls)
        before, after = work / 'locals.in', work / 'locals.out'
        need(digest(before) == 'd859bf386d79d7005794da5efef8f8f77b7c7bbe1cc587cf09bb061bbdc006f6', 'names input')
        need(digest(after) == '926c64c9c759093fe4a16f60b65f963df37489e252b0c21819c7934a31947c69', 'names output')
        a, b = before.read_bytes(), after.read_bytes()
        bad = 0
        for (x, y), result in zip(iter_unpack('<QQ', a), iter_unpack('<QQ', b)):
            need(result == (max(x, y), min(x, y)), (x, y, result))
            bad += 2 * (x < y)
        need(bad == 520192, 'wrong order control')
        print('local names, collision', collision, '1048576 results, unchanged pair differs in', bad)
        before.unlink()
        after.unlink()


def special_registers():
    cases = [('mov.u64 %0, %%clock64;', 'l', '::emu::clock_cycles()'),
             ('{ .reg .pred p; mov.pred p, %%is_explicit_cluster; selp.b32 %0, 1, 0, p; }',
              'r', '::emu::bulk::here().given')]
    for text, kind, expected in cases:
        src = f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{text}" : "={kind}"(out));'
        code, report = ptx.translate(src, strict=True)
        need(not report['refused'] and code.count(expected) == 1, (text, report, code))
    # A user register beginning with a doubled percent is still local.
    body = '{ .reg .u64 %%value; mov.u64 %%value,%1; mov.u64 %0,%%value; }'
    src = f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{body}" : "=l"(out) : "l"(in));'
    code, report = ptx.translate(src, strict=True)
    need(report['lowered'] == {'mov.u64': 2} and not report['refused'], (body, report))
    print('both CUDA special-register reads and the local register retained')


def rejections():
    # A supported prefix must be discarded too, including output binding
    # and operand side effects. Strict mode must name the same operation.
    declarations = '.reg .pred p, q; .reg .b16 h, k; .reg .b32 r; .reg .b64 wide; .reg .b8 b; '
    before = 'mov.u32 %0,%1; setp.eq.u32 p,%1,%1; '
    cases = [
        'mov.b128 {_,_},%2', 'mov.b64 {r,r},%2', 'mov.b64 {r},%2',
        'mov.b32 {h,k},%2', 'mov.b32 {h,h},%1', 'mov.b32 %0,{h,0}',
        'mov.b16 h,{b,0,0,0}', 'mov.b32 {h,k},{0,1}', 'mov.s32 {h,k},%1',
        'mov.b32 %0,0x100000000', 'mov.b64 wide,0x10000000000000000',
        'mov.b16 h,65536', 'mov.b32 %1,%0', 'mov.b32 %0,0d3ff0000000000000',
        'mov.b64 %0,0f80000000', 'mov.pred p,q', 'mov.pred p,2', 'mov.pred p,!!p',
        'mov.b32 %0,%%envreg0', 'mov.b32 %0,%%clock', 'mov.b8 b,b',
        'mov.u64 wide,%%clock64_suffix', 'mov.u64 wide,%%unknown', 'mov.u64 wide,%%laneid',
        'mov.pred p,%%unknown', 'mov.u64 %0,%%clock64', 'mov.pred p,%%clock64',
        'selp.s32 %0,%1,%2,p', 'selp.b32 %0,1,2,!q', 'selp.b32 %0,1,2,p,q',
        'setp.eq.u32 p|p,%1,%1', 'setp.eq.u32 _|_,%1,%1', 'setp.eq.u32 _,%1,%1',
        'setp.eq.u32 p|q|_,%1,%1', 'setp.ge.u16 p,%1,%1', 'setp.le.b32 p,%1,%1',
        'setp.eq.and.s32 p|q,%1,%1,q', 'setp.eq.or.s32 p|q,%1,%1',
        'setp.lo.s32 p,%1,%1', 'set.eq.s32.b16 %0,0,0,p', 'set.ge.s16.s32 %0,%1,%1',
        'min.u16x2.relu %0,%1,%1', 'min.s64 wide,%1,%1', 'add.u8x4 %0,%1',
        'max.s16x2 %0,%1,%1,%1', 'late.unknown %0,%1',
    ]
    cases += [f'{op} %0,%1,%1' for op in unsupported.names()]
    # The translator names an alternate spelling by its canonical name (selp.s32 is selp.b32).
    rows = [(declarations + before + line, ptx.SPELLINGS.get(line.split()[0], line.split()[0])) for line in cases]
    rows += [(declarations + bad + '; ' + before.rstrip('; '), '.reg') for bad in [
        '.reg .u32 %1', '.reg .b16 h', '.reg .b32 r, b', '.reg .u32 x<65>',
        '.reg .b32 _,w', '.reg .pred %%laneid', '.reg .u32 t<0>', '.reg .s32 x<4>,x3',
        '.reg .b64 %%clock64', '.reg .pred %%is_explicit_cluster']]
    reserved = ['gridid', 'globaltimer', 'current_graph_exec'] + [f'pm{i}_64' for i in range(8)]
    rows += [(declarations + '.reg .u64 %%' + reg + '; ' + before.rstrip('; '), '.reg') for reg in reserved]
    rows += [(declarations + '.reg .u64 %%' + reg + '; ' + before +
              'mov.u64 wide,%%' + reg, 'mov.u64') for reg in reserved + ['clock64', 'user']]
    need(len(rows) == 112, 'negative case count')
    for body, op in rows:
        src = ('cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{ ' + body +
               '; }" : "=r"(out()) : "r"(side_effect()), "l"(w));')
        result, rep = ptx.translate(src)
        need(not rep['lowered'] and rep['refused'] == {op: 1}, (body, rep))
        need('unsupported PTX ' + op in result and 'side_effect()' not in result and 'out()' not in result, result)
        try:
            ptx.translate(src, strict=True)
        except ptx.Refuse as exc:
            need('unsupported PTX ' + op in str(exc), (op, exc))
        else:
            raise SystemExit('unexpected translation of ' + body)
    print(len(rows), 'named fallback and strict failures, including', len(list(unsupported.names())),
          'unsupported target instructions')


if __name__ == '__main__':
    special_registers()
    rejections()
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        local_names(folder)
        positive(folder)
        mutations(folder)
        if len(sys.argv) > 4:
            local_headers(folder, Path(sys.argv[4]).resolve())
