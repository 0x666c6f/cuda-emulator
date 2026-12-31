# SPDX-License-Identifier: Apache-2.0
"""Translate the same six CUDA sources and replay all defined GB10 observations."""
import collections
import hashlib
import json
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'tools'))
import inline_ptx as ptx
import variants

GOLD = json.loads((HERE / 'gb10.json').read_text())
CXX, LIB, OPT = sys.argv[1:4]
FLAGS = [CXX, '-std=c++17', '-O' + OPT, '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
         '-fno-strict-aliasing', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-Wall', '-Wextra', '-Werror']


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def need(cond, message):
    if not cond:
        raise SystemExit(str(message))


# The one thing that the spelling of a barrier instruction leaves in a translation: its name in the message, the last argument of these calls
NAME = re.compile(r'(::emu::ptx::mbar_(?:word|arrive|check|parity)\((?:::emu::ptx::mbar_word\([^;"()]*, ""\), )?[^;"()]*, )'
                  r'"(?:cp\.async\.)?mbarrier\.[\w.:]+: invalid shared object, count or phase"(?=\))')


def nameless(code):
    return NAME.sub(r'\1""', NAME.sub(r'\1""', code))  # first of mbar_word, then of the calls around it


def build(cu, work):
    raw = work / 'raw.ii'
    out = work / 'lowered.ii'
    exe = work / 'kernel'
    subprocess.run([*FLAGS, '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', '-I', ROOT / 'emu',
                    '-I', ROOT / 'emu/include', '-x', 'c++', cu, '-o', raw],
                   check=True, cwd=work, timeout=180)
    code, report = ptx.translate(raw.read_text(), strict=True)
    need(not report['refused'], report)
    out.write_text(code)
    # -P strips system-header markers. glibc's inlined wctob compares
    # unsigned wint_t against zero on some architectures.
    subprocess.run([*FLAGS, '-Wno-type-limits', out, LIB, '-latomic', '-o', exe],
                   cwd=work, check=True, timeout=180)
    return exe, report['lowered'], nameless(code)


def dispatch():
    # The overlapping spellings belong to two paths. A public state
    # crosses assembly boundaries. Local states carry an object identity.
    bind = 'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile('
    outside = [
        ('mbarrier.arrive.noComplete.shared.b64 %0, [%1], 1;', '"=l"(z)', '"r"(a)', 'mbar_arrive('),
        ('mbarrier.arrive_drop.noComplete.release.cta.shared::cta.b64 %0, [%1+8], 1;',
         '"=l"(z)', '"l"(a)', 'mbar_arrive('),
        ('mbarrier.arrive.shared.b64 %0, [%1];', '"=l"(z)', '"r"(a)', 'bulk::arrive'),
        ('mbarrier.pending_count.b64 %0, %1;', '"=r"(z)', '"l"(s)', 'mbarrier_pending('),
        ('{ .reg .pred p; mbarrier.test_wait.shared.b64 p, [%1], %2; selp.b32 %0,1,0,p; }',
         '"=r"(z)', '"r"(a), "l"(s)', 'bulk::wait_state'),
        ('mbarrier.init.shared.b64 [%0+8], 1;', '', '"r"(a)', 'bulk::init'),
        ('mbarrier.init.shared.b64 [%0], 1;', '', '"l"(a)', 'bulk::init'),
        ('mbarrier.arrive.shared::cluster.b64 _, [%0];', '', '"r"(a)', 'bulk::arrive'),
        ('mbarrier.arrive.expect_tx.shared.b64 %0, [%1], 16;', '"=l"(z)', '"r"(a)', 'bulk::arrive'),
        ('mbarrier.arrive.relaxed.cta.shared.b64 %0, [%1];', '"=l"(z)', '"r"(a)', 'bulk::arrive'),
    ]
    for body, out, inp, expected in outside:
        result, rep = ptx.translate(bind + f'"{body}" : {out} : {inp});', strict=True)
        need(expected in result and not rep['refused'], (body, result))
    body = ('{ .reg .pred p; .reg .b64 s; mbarrier.arrive.shared.b64 s,[%1]; '
            'mbarrier.try_wait.shared.b64 p,[%1],s; selp.b32 %0,1,0,p; }')
    result, _ = ptx.translate(bind + f'"{body}" : "=r"(z) : "r"(a));', strict=True)
    need('mbar_check(' in result and 'mbar_arrive(' in result, result)
    print('private state kept local and', len(outside), 'transaction forms reached')


def syntax():
    # An unhandled template must not leave the first operation executable.
    normal = 'mbarrier.arrive.shared.b64 s, [%1];'
    partial = 'mbarrier.arrive_drop.noComplete.shared.b64 s, [%1], 1;'
    wait = 'mbarrier.test_wait.shared.b64 p, [%1], s;'
    query = 'mbarrier.pending_count.b64 %0, s;'
    copy = 'cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%1], [%2], 16, [%1];'
    rows = [
        (partial + copy + 'mbarrier.inval.shared.b64 [%1];' + wait, 'mbarrier.test_wait.shared.b64', 'r'),
        (partial + copy + 'mbarrier.arrive.shared.b64 _, [%1];' + query, 'mbarrier.pending_count.b64', 'r'),
        (partial + copy + 'prefetch.global.L2 [s];', 'prefetch.global.L2', 'r'),
        # A CUDA output of the right width is valid (dispatch and
        # external below). A private token still cannot escape.
        ('mbarrier.arrive.noComplete.shared.b64 %0, [%1], 1;', 'mbarrier.arrive.noComplete.shared.b64', 'r'),
        ('mbarrier.arrive.noComplete.shared.b64 %0, [%1];', 'mbarrier.arrive.noComplete.shared.b64', 'l'),
        ('mbarrier.arrive.noComplete.shared.b64 _, [%1+8], 1; mov.u32 %0, %%tid.x;',
         'mbarrier.arrive.noComplete.shared.b64', 'r'),
        (partial + 'mov.b64 %0, s;', 'mov.b64', 'l'),
        (partial + 'mbarrier.arrive.noComplete.shared.b64 s, [%1], 1;', 'mbarrier.arrive.noComplete.shared.b64', 'l'),
        ('mbarrier.arrive.shared.b64 %0, [%1];', 'mbarrier.arrive.shared.b64', 'r'),
        ('mbarrier.pending_count.b64 %0, %1;', 'mbarrier.pending_count.b64', 'r'),
        ('mbarrier.test_wait.shared.b64 p, [%1], %1;', 'mbarrier.test_wait.shared.b64', 'r'),
        (normal + query, 'mbarrier.pending_count.b64', 'r'),
        (partial + 'mbarrier.inval.shared.b64 [%1];' + wait, 'mbarrier.test_wait.shared.b64', 'r'),
        (partial + 'mbarrier.arrive.shared.b64 _, [%1];' + query, 'mbarrier.pending_count.b64', 'r'),
        (normal + 'prefetch.global.L2 [s];', 'prefetch.global.L2', 'r'),
        (normal + normal, 'mbarrier.arrive.shared.b64', 'r'),
        ('mbarrier.arrive.noComplete.shared.b64 s, [%1];', 'mbarrier.arrive.noComplete.shared.b64', 'r'),
        (partial + 'mbarrier.arrive.relaxed.cta.shared.b64 _, [%1];' + query, 'mbarrier.pending_count.b64', 'r'),
        ('mbarrier.init.layout::v1.shared.b64 [%1], 1;', 'mbarrier.init.layout::v1.shared.b64', 'r'),
        ('mbarrier.arrive.shared::cluster.b64 s, [%1];', 'mbarrier.arrive.shared::cluster.b64', 'r'),
        ('mbarrier.test_wait.parity.shared.b64 p, [%1], 1, 200;', 'mbarrier.test_wait.parity.shared.b64', 'r'),
        ('cp.async.mbarrier.arrive.noinc.shared.b64 [%1];', 'cp.async.mbarrier.arrive.noinc.shared.b64', 'r'),
        ('cp.async.mbarrier.arrive.noinc.b64 [%1];', 'cp.async.mbarrier.arrive.noinc.b64', 'r'),
        ('mbarrier.inval.b64 [%1];', 'mbarrier.inval.b64', 'r'),
        (partial + 'mbarrier.arrive.expect_tx.shared.b64 _, [%1], 16;' + query, 'mbarrier.pending_count.b64', 'r'),
        ('mbarrier.init.b64 [%1], 1;', 'mbarrier.init.b64', 'r'),
        ('mbarrier.init.shared.b64 [%0], 1;', 'mbarrier.init.shared.b64', 'r'),
        ('mbarrier.init.shared.b64 [%1], 1;' + normal + 'unsupported.u32 %0;', 'unsupported.u32', 'r'),
    ]
    for body, op, kind in rows:
        src = ('cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile('
               '"{ .reg .b64 s; .reg .pred p; ' + body + ' }" : "=' + kind + '"(z) : "r"(a), "l"(t));')
        result, rep = ptx.translate(src)
        need(not rep['lowered'] and rep['refused'] == {op: 1}, (body, rep))
        need('unsupported PTX ' + op in result and 'mbar_word(' not in result, result)
        try:
            ptx.translate(src, strict=True)
        except ptx.Refuse as exc:
            need('unsupported PTX ' + op in str(exc), (op, exc))
        else:
            raise SystemExit('unsupported instruction accepted')
    print(len(rows), 'named translation refusals and strict diagnostics checked')
    # A state in an ordinary register, which is what CUDA's own functions return, and other scopes: tests/ptx_bulk has what they give.
    taken = [
        ('mbarrier.arrive.shared.b64 %0, [%1];', 'l'),
        ('mbarrier.pending_count.b64 %0, %2;', 'r'),
        ('mbarrier.test_wait.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p;', 'r'),
        ('mbarrier.arrive.relaxed.cta.shared.b64 s, [%1]; mbarrier.pending_count.b64 %0, s;', 'r'),
        ('mbarrier.arrive.shared::cluster.b64 _, [%1]; mov.u32 %0, %%tid.x;', 'r'),
        ('mbarrier.arrive.expect_tx.shared.b64 s, [%1], 16; mbarrier.pending_count.b64 %0, s;', 'r'),
    ]
    for body, kind in taken:
        _, rep = ptx.translate('cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile('
                               '"{ .reg .b64 s; .reg .pred p; ' + body + ' }" : "=' + kind + '"(z) : "r"(a), "l"(t));', strict=True)
        need(not rep['refused'] and rep['lowered'], (body, rep))
    print(len(taken), 'statements with a visible state or another scope taken')


def runtime(work):
    why = ['__mbarrier_init needs'] * 2 + ['mbarrier.init.shared.b64'] * 2 + [
        'mbarrier.init.b64', 'has not set up', 'mbarrier.arrive.shared.b64',
        'mbarrier.arrive.noComplete.shared.b64', 'mbarrier.arrive_drop.b64', 'mbarrier.arrive.b64',
        'mbarrier.test_wait.parity.b64', 'mbarrier.try_wait.b64', 'has not set up',
        'mbarrier.arrive_drop.b64', 'before a wait', 'has not made invalid',
        'mbarrier.arrive.shared::cta.b64', 'mbarrier.arrive_drop.noComplete.shared.b64',
        'mbarrier.arrive.noComplete.shared.b64', 'mbarrier.arrive.noComplete.shared.b64',
        'mbarrier.arrive.noComplete.shared.b64', 'mbarrier.arrive.noComplete.shared.b64']
    exe, *_ = build(HERE / 'invalid.cu', work)
    for n, reason in enumerate(why):
        p = subprocess.run([exe, str(n)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           cwd=work, timeout=15)
        need(p.returncode == -signal.SIGABRT and reason.encode() in p.stderr, (n, p.returncode, p.stderr))
    print(len(why), 'invalid operations rejected at execution')
    # Require the spelling of the operation, not just a generic scheduler
    # error. Counts 1 and 2 at a fresh one-arrival object differ by one.
    message = b'mbarrier.arrive.shared::cta.b64: invalid shared object, count or phase'
    for n in range(22, 30):
        result = subprocess.run([exe, str(n)], capture_output=True, timeout=15, cwd=work)
        if n in (22, 25, 29):
            need(result.returncode == 0 and not result.stderr, (n, result))
        else:
            need(result.returncode == -signal.SIGABRT and message in result.stderr, (n, result))
    print('5 excess counts stopped at the named arrival and 3 adjacent legal counts advanced the phase')


def positive(work):
    reached = collections.Counter()
    total = 0
    ran = {}  # program -> the modes that are translated to it. A second one would run it on the same inputs again
    for mode in variants.MODES:
        path = work / (mode + '.cu')
        variants.make(mode, path)
        need(digest(path) == GOLD['modes'][mode], mode)
        exe, operations, program = build(path, work)
        reached.update(operations)
        ran.setdefault(program, []).append(mode)
        if len(ran[program]) > 1:
            continue
        for tag in ('first', 'second'):
            target = work / (mode + '-' + tag)
            target.mkdir()
            args = [exe] if tag == 'first' else [exe, '--permute']
            subprocess.run(args, cwd=target, timeout=180, check=True)
            for name, reference in GOLD['files'][tag].items():
                file = target / name
                need(file.stat().st_size == reference['bytes'] and digest(file) == reference['sha256'],
                     (mode, tag, name))
                total += reference['bytes']
                file.unlink()
    need(set(reached) == ptx.MB_OPS | {'selp.b32', 'cp.async.cg.shared.global'}, sorted(reached))
    # CUDA's spelling is the .shared one to the translator, as to ptxas: the same program, and GB10 gave the same files for it
    need(any({'shared', 'header'} <= set(modes) for modes in ran.values()), ran.values())
    print(len(ptx.MB_OPS), 'barrier instruction spellings matched', total, 'GB10 bytes including inputs, by one program each for', ' and for '.join(', '.join(m) for m in ran.values()))


def interleaved(work):
    # PTX 9.5, sm_121a, using exactly this CUDA source with nvcc 13.5.
    path = HERE / 'interleave.cu'
    reference = {
        'interleave.cu': '434c6e1243df4aca62a4cd6ced59f87294a959f721c46fca338be28ef56b0284',
        'interleave.in': '5db6715e063a4f33724dc3b1aa68a322d9ca84221bae4ea3ff28f4299735cdfc',
        'interleave.out': '267e3343ad7df4e85014ceb16a0f95de40080da2ffd66def9c5873b9e0b4a086',
    }
    need(digest(path) == reference[path.name], path)
    for wrong in (False, True):
        if wrong:
            raw = path.read_text()
            old = 'selp.b32 %0, 7, 0, p'
            need(raw.count(old) == 1, old)
            path = work / 'wrong.cu'
            path.write_text(raw.replace(old, 'selp.b32 %0, 0, 7, p'))
        program, *_ = build(path, work)
        status = subprocess.run([program], cwd=work, timeout=180)
        need(status.returncode == (9 if wrong else 0), status)
        for name in ('interleave.in', 'interleave.out'):
            changed = digest(work / name) != reference[name]
            need(changed == (wrong and name == 'interleave.out'), (name, wrong))
    print('both transaction phases matched the GB10 and the inverted observation was detected')


def transfers(work):
    # The two original kernels differ only in the spelling of addresses.
    # In both, read the private state after starting each of three transfers.
    source = (HERE / 'transfer.cu').read_text()
    register = source.replace('const U base = at(smem + slot), bar =', 'const U bar =')
    register = register.replace('+8]', ']').replace('"r"(base)', '"r"(bar)').replace('"l"(L(bar))', '"r"(bar)')
    old = 'selp.b32 %1, 13, 5, p'
    need(source.count(old) == 1, old)
    wrong = source.replace(old, 'selp.b32 %1, 5, 13, p')
    references = {
        'transfer.cu': '08443db84ddcddc109ce42dd4ea365cea928a08759546f7ebd7ff34fb5b15bf7',
        'register.cu': '68d086c4bec33b14006560b2de0151c718f3ea50790dd5616e54ee0efa63e60f',
        'transfer.in': 'a9f90585c2beecbc6049f70a357b25b61d83273bd5309be2b5f505eccff01f15',
        'transfer.out': 'c41686ad23bf29de629285b4e66b104c9b5ad794db8b68f997b1571da95feb73'
    }
    for file, text in [('transfer.cu', source), ('register.cu', register), ('wrong.cu', wrong)]:
        path = work / file
        path.write_text(text)
        mutation = file == 'wrong.cu'
        if not mutation:
            need(digest(path) == references[file], file)
        program, *_ = build(path, work)
        status = subprocess.run([program], cwd=work, timeout=180)
        need(status.returncode == (9 if mutation else 0), status)
        for name in ('transfer.in', 'transfer.out'):
            changed = digest(work / name) != references[name]
            need(changed == (mutation and name == 'transfer.out'), (file, name))
    print('both address forms matched the GB10 after copy, store and reduction. Reversed predicate detected.')


def external(work):
    # The token crosses a C++ binding but is consumed only as a token.
    source = HERE / 'external.cu'
    need(digest(source) == '3bcf64c5c35806092d6ea136a69b735add320a75ec9ac7bff217f20ec5778387', source)
    program, *_ = build(source, work)
    subprocess.run([program], cwd=work, timeout=180, check=True)
    file = work / 'external.out'
    need(file.stat().st_size == 2097152 and
         digest(file) == '8b72e66dcd92b510bf63895f59cd2a1305e16d20c5900c4102066ec30b03c0d5', file)
    print('counted CUDA state with bytes outstanding matched the GB10')


def boundary(work):
    # Every positive count and positive number of transaction bytes.
    source = HERE / 'boundary.cu'
    need(digest(source) == '539cc75ed44b6ea88a418b886948d527cbf2a6a172d183344defcd4bdb2a0b4d', source)
    program, ops, _ = build(source, work)
    need(ops['mbarrier.arrive.shared::cta.b64'] == 2, ops)
    subprocess.run([program], cwd=work, timeout=180, check=True)
    for name, length, sha in (
        ('boundary.in', 8388608, '92a08704831fe055f2a6d2faf077fdc482133c53406af35910748c3a0b5bd6f8'),
        ('boundary.out', 16777216, '32bc41234dc4da0ee7e176e3aabb5135a2c8141e67bf708c2d1f4164e4b91a11'),
    ):
        f = work / name
        need(f.stat().st_size == length and digest(f) == sha, name)
    print('all 1048575 legal arrival counts matched GB10 with and without bytes outstanding')


def mutations(work):
    # Both mutations stay well-defined. One reverses the observation,
    # one takes the transferred data from a different completed lane.
    original = (HERE / 'arrivals.cu').read_text()
    for before, after, wrong in [('selp.b32 %0, 9, 3', 'selp.b32 %0, 3, 9', 'arrivals.out'),
                                 ('tid ^ 96u', 'tid ^ 64u', 'tiles.out')]:
        need(original.count(before) == 1, before)
        path = work / 'mutated.cu'
        path.write_text(original.replace(before, after))
        exe, *_ = build(path, work)
        p = subprocess.run([exe], cwd=work, timeout=180)
        need(p.returncode == 9, (wrong, p.returncode))
        for name, reference in GOLD['files']['first'].items():
            need((digest(work / name) != reference['sha256']) == (name == wrong), (wrong, name))
    print('both deliberate output substitutions detected')


if __name__ == '__main__':
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory() as d:
        syntax()
        dispatch()
        runtime(Path(d))
        positive(Path(d))
        interleaved(Path(d))
        transfers(Path(d))
        external(Path(d))
        boundary(Path(d))
        mutations(Path(d))
