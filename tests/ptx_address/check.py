# SPDX-License-Identifier: Apache-2.0
"""Replay CUDA address-space tests. No CUDA runtime, toolkit or device required."""
import hashlib
import json
from pathlib import Path
import resource
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLD = json.loads((HERE / 'gb10.json').read_text())['sha256']
TOOL = ROOT / 'tools' / 'inline_ptx.py'
FLAGS = ['-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-ffp-contract=off',
         '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include', '-DCUDA_EMULATOR_TRANSLATE_PTX']


def need(ok, what):
    if not ok:
        sys.exit(what)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(work, *cmd):
    subprocess.run(cmd, check=True, cwd=work, timeout=120)


def build(work, cxx, opt, lib, name):
    key = {'copy': 'pipeline', 'chain': 'pipeline', 'bad': 'mapping', 'off': 'rejections'}.get(name, name)
    exe = work / name
    raw, translated, report = (work / (name + suf) for suf in ['.ii', '.lowered.ii', '.json'])
    flags = [cxx, *FLAGS, '-O' + opt]
    if name == 'rejections':
        flags.append('-DCUDA_EMU_ATOMICS')
    if name == 'chain':
        flags.extend(['-DCUDA_EMU_ATOMICS', '-DUPDATE128'])
    if name == 'off':
        flags.append('-DWITHOUT_CLUSTER')
    source = HERE / (key + '.cu')
    if name == 'bad':
        text = source.read_text()
        # Emulate a mistaken implementation testing only the executing block.
        old = 'CHECK(2, "shared::cluster")'
        need(text.count(old) == 1, 'fault site missing')
        source = work / 'altered.cu'
        source.write_text(text.replace(old, 'CHECK(2, "shared::cta")'))
    run(work, *flags, '-x', 'c++', '-E', '-P', source, '-o', raw)
    strict = [] if key == 'rejections' else ['--strict']
    run(work, sys.executable, '-IB', TOOL, raw, '-o', translated, '--report', report, *strict)
    run(work, *flags, translated, lib, '-latomic', '-o', exe)
    return json.loads(report.read_text())


def layout(work):
    # Device virtual addresses are process-specific. Record the global delta
    # only after checking that cvta.global is the identity for every pointer.
    raw = (work / 'probe.trace').read_bytes()
    need(len(raw) == 98304 * 32, 'trace length')
    encoded = bytearray()
    for i, (ptr, base, specific, alias) in enumerate(struct.iter_unpack('<4Q', raw)):
        lane, kind = divmod(i, 6)
        need(alias == specific and specific - base == 4 * ((37 * lane + 5 * kind) % 64), 'layout')
        if kind == 0:
            need(ptr == specific, 'global address was not identical')
            specific -= base
            base = 0
        encoded.extend(struct.pack('<II', base, specific))
    need(digest(encoded) == GOLD['classify']['layout'], 'state-space words differ from GB10')


def rejects(work):
    errors = {
        'host': 'cvta.to.global.u64', 'after': 'cvta.to.local.u64', 'shared': 'cvta.to.global.u64',
        'constant': 'cvta.to.global.u64', 'not-entry': 'cvta.to.param.u64',
        'missing': 'cvta.param.u64', 'overflow': 'cvta.const.u64', 'gap': 'cvta.const.u64',
        'low': 'cvta.shared.u64', 'high': 'cvta.shared.u64', 'wide': 'cvta.shared::cluster.u64',
        'outside': 'mapa.u64', 'outside32': 'mapa.shared::cluster.u32', 'not-shared': 'getctarank.u64',
        'guard': 'getctarank.u64', 'unbound': 'isspacep.global', 'bad-reg': 'cvta.to.local.u64',
        'bad-suffix': 'isspacep.cluster', 'bad-mode': 'cvta.local.u32', 'generic32': 'mapa.u32',
        'bad-count': 'mapa.u64', 'no-cluster': 'getctarank.u64',
        'collision': 'ambiguous address bindings', 'overlap': 'ambiguous address bindings',
        'wrap': 'invalid address binding', 'shadow': 'binding overlaps shared',
        'constant-load': 'ld.global: address binding', 'param-extent': 'ld.global: address binding',
        'param-store': 'st.global: address binding', 'constant-copy': 'cp.async: address binding',
        'constant-prefetch': 'prefetch.global: address binding', 'param-atomic': 'atom.global.exch.b128',
    }
    for case, reason in errors.items():
        exe = 'off' if case == 'no-cluster' else 'rejections'
        p = subprocess.run([work / exe, case], cwd=work, capture_output=True, timeout=15)
        need(p.returncode == -signal.SIGABRT and reason.encode() in p.stderr, (case, p.returncode, p.stderr))
    print(len(errors), 'invalid operations and bindings rejected')


def main():
    cxx, lib, opt = sys.argv[1:]
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory() as td:
        w = Path(td)
        for name, value in json.loads((HERE / 'gb10.json').read_text())['source'].items():
            need(digest((HERE / name).read_bytes()) == value, 'GB10 fixture source changed ' + name)
        tested = set()
        expected = bytearray()
        for name, stem in [('classify', 'probe'), ('mapping', 'mapping'), ('bad', 'mapping'),
                           ('copy', 'pipeline'), ('chain', 'pipeline')]:
            report = build(w, cxx, opt, Path(lib).resolve(), name)
            need(not report['refused'], 'unexpected refusal')
            if name != 'bad':
                tested.update(report['lowered'])
            src, dst = w / (stem + '.in'), w / (stem + '.out')
            for path in (src, dst):
                if path.exists():
                    path.unlink()
            run(w, w / name)
            gold = GOLD['mapping' if name == 'bad' else name]
            need(digest(src.read_bytes()) == gold['in'], name + ' inputs')
            data = dst.read_bytes()
            if name == 'bad':
                need(digest(data) != gold['out'] and data == expected, 'wrong peer fault profile')
                continue
            need(digest(data) == gold['out'], name + ' outputs')
            if name == 'classify':
                layout(w)
            if name == 'mapping':
                expected = bytearray(data)
                peers = 0
                for pos in range(0, len(data), 80):
                    self, own, cluster = struct.unpack_from('<3I', data, pos)
                    need(self == own and cluster == 1, 'predicate alias')
                    if not own:
                        struct.pack_into('<I', expected, pos + 8, 0)
                        peers += 1
                need(peers == 49152, 'remote peer control')
            print(name, len(data), 'GB10 bytes match')
        info = build(w, cxx, opt, Path(lib).resolve(), 'layouts')
        need(not info['refused'], 'layout refusal')
        for seed, args in [('first', []), ('second', ['--holdout'])]:
            run(w, w / 'layouts', *args)
            for ext in ('in', 'out'):
                path = w / ('layout.' + ext)
                need(digest(path.read_bytes()) == GOLD['layout-' + seed][ext], 'mixed ' + seed + ' ' + ext)
                path.unlink()
            print(seed, '42 mixed shared layouts match')
        names = {op for op in tested if op.startswith(('isspacep.', 'cvta.', 'mapa.', 'getctarank.'))}
        need(len(names) == 30, sorted(names))
        for mode in ['rejections', 'off']:
            report = build(w, cxx, opt, Path(lib).resolve(), mode)
            need(sum(report['refused'].values()) == 5, report)
        rejects(w)


if __name__ == '__main__':
    main()
