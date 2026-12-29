# SPDX-License-Identifier: Apache-2.0
"""Optional replay of five kernels and their device helpers using original CUDA definitions."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLD = json.loads((HERE / 'gb10.json').read_text())['sha256']
MMA = 'mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32'


def need(value, message):
    if not value:
        sys.exit(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(work, options):
    def run(*cmd):
        subprocess.run(cmd, check=True, cwd=work, timeout=120)

    for name in [key for key in GOLD if key.endswith(('.cu', '.h'))]:
        need(digest(HERE / name) == GOLD[name], 'capture source changed: ' + name)
    crate = options.fixture.resolve()
    run(sys.executable, '-IB', HERE / 'fixture.py', crate, work)
    flags = [options.cxx, '-std=c++17', '-O' + options.optimization, '-fno-strict-aliasing',
             '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread',
             '-I', ROOT / 'emu', '-I', ROOT / 'emu/include', '-I', crate / 'kernels',
             '-I', crate / 'include', '-I', work]
    for name, prefetch in [('batch', 2), ('columns', 4), ('gdp', 2), ('helpers', 2)]:
        raw = work / (name + '.raw.ii')
        run(*flags, '-x', 'c++', '-E', '-P', '-D__CUDA_ARCH__=1210', '-D__CUDA_ARCH_SPECIFIC__=1210',
            '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / (name + '.cu'), '-o', raw)
        for flipped in ([False, True] if name in ('batch', 'helpers') else [False]):
            if flipped:
                if name == 'batch':
                    # The two B registers serve distinct column ranges. A broken
                    # binding can leave all twelve shapes mutually consistent.
                    pattern = MMA + ' {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}'
                    wrong = pattern.replace('%8,%9', '%9,%8')
                else:
                    pattern = 'rsqrt.approx.ftz.f32'
                    wrong = 'rcp.approx.ftz.f32'
                text = raw.read_text()
                need(text.count(pattern) == 1, 'cannot identify ' + pattern)
                raw.write_text(text.replace(pattern, wrong))
            tag = name + ('-bad' if flipped else '')
            dest = work / (tag + '.ii')
            report = work / (tag + '.json')
            run(sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py', raw, '--strict',
                '--report', report, '-o', dest)
            ops = json.loads(report.read_text())
            need(not ops['refused'] and ops['lowered'].get('prefetch.global.L2') == prefetch, ops)
            if name == 'helpers' and not flipped:
                need(len(ops['lowered']) == 39, ops)
            exe = work / tag
            run(*flags, dest, options.library.resolve(), '-o', exe)
            # A fault variant must write both files itself. It must not be
            # possible to pass with the reference executable's input file.
            src, result = (work / (name + ext) for ext in ('.in', '.out'))
            for artifact in (src, result):
                if artifact.exists():
                    artifact.unlink()
            run(exe)
            need(src.is_file() and result.is_file(), tag + ' missing replay files')
            need(digest(src) == GOLD[src.name], tag + ' inputs differ')
            if not flipped:
                need(digest(result) == GOLD[result.name], tag + ' differs from GB10')
                reference = memoryview(result.read_bytes()).cast('I')
                print(tag, len(reference), 'output words including guards match GB10')
                continue
            data = memoryview(result.read_bytes()).cast('I')
            need(len(data) == len(reference) and data[-32:] == reference[-32:], 'overwrote a guard')
            if name == 'batch':
                need(len(data) == 237120 + 32, 'wrong batch size')
                diff = sum(a != b for a, b in zip(data[:-32], reference[:-32]))
                need(diff == 237120, 'unexpected reversed MMA error count')
            else:
                start = 134 * 65536
                need(data[:start] == reference[:start], 'the instruction fault affected an earlier kernel')
                diff = 0
                for field in range(4):
                    changed = sum(a != b for a, b in zip(data[start+field:-32:4], reference[start+field:-32:4]))
                    if field == 2:
                        need(changed == 655356, 'unexpected reciprocal error count')
                        diff = changed
                    else:
                        need(changed == 0, 'the fault affected a different output')
            print(tag, diff, 'words changed by the PTX fault')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cxx')
    parser.add_argument('library', type=Path)
    parser.add_argument('optimization', choices=['0', '3'])
    parser.add_argument('fixture', type=Path)
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='inline-ptx-kernels-') as folder:
        replay(Path(folder), parser.parse_args())


if __name__ == '__main__':
    main()
