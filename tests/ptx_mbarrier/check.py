# SPDX-License-Identifier: Apache-2.0
"""Translate the same six CUDA sources and replay all defined GB10 observations."""
import collections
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
    return exe, report['lowered']


def syntax():
    # An unhandled template must not leave the first operation executable.
    normal = 'mbarrier.arrive.shared.b64 s, [%1];'
    partial = 'mbarrier.arrive_drop.noComplete.shared.b64 s, [%1], 1;'
    wait = 'mbarrier.test_wait.shared.b64 p, [%1], s;'
    query = 'mbarrier.pending_count.b64 %0, s;'
    rows = [
        ('mbarrier.arrive.shared.b64 %0, [%1];', 'mbarrier.arrive.shared.b64', 'r'),
        (normal + query, 'mbarrier.pending_count.b64', 'r'),
        (partial + 'mbarrier.inval.shared.b64 [%1];' + wait, 'mbarrier.test_wait.shared.b64', 'r'),
        (partial + 'mbarrier.arrive.shared.b64 _, [%1];' + query, 'mbarrier.pending_count.b64', 'r'),
        (normal + 'prefetch.global.L2 [s];', 'prefetch.global.L2', 'r'),
        (normal + normal, 'mbarrier.arrive.shared.b64', 'r'),
        ('mbarrier.arrive.noComplete.shared.b64 s, [%1];', 'mbarrier.arrive.noComplete.shared.b64', 'r'),
        ('mbarrier.init.layout::v1.shared.b64 [%1], 1;', 'mbarrier.init.layout::v1.shared.b64', 'r'),
        ('mbarrier.test_wait.parity.shared.b64 p, [%1], 1, 200;', 'mbarrier.test_wait.parity.shared.b64', 'r'),
        ('cp.async.mbarrier.arrive.noinc.shared.b64 [%1];', 'cp.async.mbarrier.arrive.noinc.shared.b64', 'r'),
        ('mbarrier.init.b64 [%1], 1;', 'mbarrier.init.b64', 'r'),
        ('mbarrier.init.shared.b64 [%2], 1;', 'mbarrier.init.shared.b64', 'r'),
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
        'mbarrier.arrive_drop.b64', 'before a wait', 'has not made invalid']
    exe, _ = build(HERE / 'invalid.cu', work)
    for n, reason in enumerate(why):
        p = subprocess.run([exe, str(n)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           cwd=work, timeout=15)
        need(p.returncode == -signal.SIGABRT and reason.encode() in p.stderr, (n, p.returncode, p.stderr))
    print(len(why), 'invalid operations rejected at execution')


def positive(work):
    reached = collections.Counter()
    total = 0
    for mode in variants.MODES:
        path = work / (mode + '.cu')
        variants.make(mode, path)
        need(digest(path) == GOLD['modes'][mode], mode)
        exe, operations = build(path, work)
        reached.update(operations)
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
    print(len(ptx.MB_OPS), 'barrier instruction spellings matched', total, 'GB10 bytes including inputs')


def mutations(work):
    # Both mutations stay well-defined. One reverses the observation,
    # one takes the transferred data from a different completed lane.
    original = (HERE / 'arrivals.cu').read_text()
    for before, after, wrong in [('selp.b32 %0, 9, 3', 'selp.b32 %0, 3, 9', 'arrivals.out'),
                                 ('tid ^ 96u', 'tid ^ 64u', 'tiles.out')]:
        need(original.count(before) == 1, before)
        path = work / 'mutated.cu'
        path.write_text(original.replace(before, after))
        exe, _ = build(path, work)
        p = subprocess.run([exe], cwd=work, timeout=180)
        need(p.returncode == 9, (wrong, p.returncode))
        for name, reference in GOLD['files']['first'].items():
            need((digest(work / name) != reference['sha256']) == (name == wrong), (wrong, name))
    print('both deliberate output substitutions detected')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as d:
        syntax()
        runtime(Path(d))
        positive(Path(d))
        mutations(Path(d))
