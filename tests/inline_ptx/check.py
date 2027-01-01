# SPDX-License-Identifier: Apache-2.0
"""Rebuild from CUDA C++ with the opt-in pass. CTest needs neither CUDA nor a GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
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
PASS = [sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py']
GOLD = json.loads((HERE / 'gb10.json').read_text())
FLAGS = ['-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-ffp-contract=off',
         '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
APPROX = ('ex2', 'rcp', 'rsqrt')


def need(ok, message):
    if not ok:
        sys.exit(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(work, *cmd, data=None):
    subprocess.run(cmd, cwd=work, timeout=90, check=True, input=data)


def rejects(work, cmd, diagnostic, status, data=None):
    r = subprocess.run(cmd, cwd=work, timeout=60, capture_output=True, input=data)
    stderr = r.stderr.decode(errors='replace')
    need(r.returncode == status and diagnostic in stderr,
         f'{cmd} returned {r.returncode}, expected {status} with {diagnostic}\n{stderr}')


def prepare(options, work, source, *, legacy=False, swap=False):
    name = source.stem + ('_legacy' if legacy else '_swapped' if swap else '')
    executable = work / name
    flags = [options.cxx, *FLAGS, options.optimization]
    if options.fixture:
        crate = options.fixture.resolve()
        flags += ['-I', crate / 'kernels', '-I', crate / 'include', '-I', work,
                  '-D__CUDA_ARCH__=1210', '-D__CUDA_ARCH_SPECIFIC__=1210']
    original, translated = work / (name + '.raw.ii'), work / (name + '.ii')
    define = [] if legacy else ['-DCUDA_EMULATOR_TRANSLATE_PTX']
    if swap:
        # Only the PTX operand order changes. Reuse this exact preprocessed
        # unit from the real replay, never a new compiler invocation.
        original.write_bytes((work / 'replay.raw.ii').read_bytes())
    else:
        run(work, *flags, '-x', 'c++', '-E', '-P', *define, source, '-o', original)
    if legacy:
        translated = original
    else:
        if swap:
            # Feed the actual pass an incorrect operand order. A checker that
            # only compares shapes or aggregates would miss these swapped lanes.
            s = original.read_text()
            target = 'cvt.rn.f16x2.f32 %0,%1,%2;'
            need(s.count(target) == 1, 'could not seed the wrong packing order')
            original.write_text(s.replace(target, 'cvt.rn.f16x2.f32 %0,%2,%1;'))
        report = work / (name + '.json')
        strict = [] if options.controls else ['--strict']
        run(work, *PASS, original, '-o', translated, '--report', report, *strict)
        ops = json.loads(report.read_text())
        if source.name == 'controls.cu':
            rejects(work, [*PASS, original, '-o', work / 'strict.ii', '--strict'], 'unimplemented.plain', 1)
        else:
            need(not ops['refused'], ops)
            if source.name == 'replay.cu':
                need(len(ops['lowered']) == 40, ops)
    return [*flags, translated, options.library.resolve(), '-o', executable]


def compile_all(work, *commands):
    # Independent binaries and translations share no output files. Compile
    # at most two at once. Run them serially because they write the same data.
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run, work, *cmd) for cmd in commands]
        for task in futures:
            task.result()
    return [cmd[-1] for cmd in commands]


def verify(work, names):
    mismatch = []
    for name in names:
        path = work / name
        actual = sha(path)
        print(name, path.stat().st_size // 4, 'words', actual, flush=True)
        if actual != GOLD['sha256'][name]:
            mismatch.append(name)
    return mismatch


def replay(options, work):
    fixture = options.fixture
    source = HERE / ('production.cu' if fixture else 'replay.cu')
    need(sha(source) == GOLD['source'][source.name], 'the capture source changed, revalidate on GB10')
    if fixture:
        run(work, sys.executable, '-IB', HERE / 'production.py', fixture.resolve(), work)
    builds = [prepare(options, work, source)]
    if not fixture:
        builds.append(prepare(options, work, source, swap=True))
    app, *controls = compile_all(work, *builds)
    run(work, app)
    names = [name + ext for name in (['production'] if fixture else ['scalar', 'matrix', 'memory'])
             for ext in ('.in', '.out')]
    mismatch = verify(work, names)
    need(not mismatch, f'GB10 mismatch in {mismatch}')
    if not fixture:
        for op in APPROX:
            run(work, app, op)
        need(not verify(work, APPROX), 'GB10 approximate instruction mismatch')
        run(work, controls[0])
        need(verify(work, names) == ['scalar.out'], 'expected only scalar.out to change after the operand swap')
        print('detected swapped FP16 operands')


def tiny(options, work):
    source = HERE / 'tiny.cu'
    need(sha(source) == GOLD['source'][source.name], 'the underflow capture source changed')
    app, = compile_all(work, prepare(options, work, source))
    run(work, app)
    need(not verify(work, ['tiny.in', 'tiny.out']), 'GB10 underflow mismatch')


def controls(options, work):
    source = HERE / 'controls.cu'
    plain, app = compile_all(work, prepare(options, work, source, legacy=True), prepare(options, work, source))
    for mode in ('plain', 'volatile', 'gnu'):
        for program in (plain, app):
            rejects(work, [program, mode], 'unimplemented.' + mode, -signal.SIGABRT)
    # The GNU aliases must stop in both modes before the input is evaluated.
    for index in range(12):
        name = f'alias{index}'
        rejects(work, [plain, name], f'unsupported.keyword{index};', -signal.SIGABRT)
        rejects(work, [app, name], f'unsupported PTX unsupported.keyword{index}: unsupported opcode', -signal.SIGABRT)
    source = HERE / 'aliases.cu'
    need(sha(source) == 'be62947186bf0a3b379ca196d4479ccdb9dd92a291730800a46da2bd57b39362',
         'alias input changed, revalidate on GB10')
    alias_app, = compile_all(work, prepare(options, work, source))
    ops = json.loads((work / 'aliases.json').read_text())
    need(ops['lowered'] == {'cvt.u32.u16': 12} and not ops['refused'], ops)
    run(work, alias_app)
    observed = work / 'aliases.out'
    need(observed.stat().st_size == 3670016 and
         sha(observed) == 'b0daa227d92667b9fc6073fbfa54ed80216663aa86f3320105460811158055a7',
         'asm spelling or operand evaluation differed from GB10')
    print('12 GNU combinations match 917504 GB10 words and stop before evaluating unsupported operands')
    for mode in ('ok', 'warp'):
        run(work, app, mode)
    bad = {
        'partial': 'unknown.last', 'predicate': 'mov.b32', 'read': 'expected initialized r',
        'write': 'expected writable r', 'unset': 'output %0 never written', 'wrong': 'expected initialized h',
        'local': 'expected initialized h register, got t', 'vector': 'duplicate vector destination',
        'policy': 'fraction outside (0, 1]', 'suffix': 'cvt.rn.f16x2.f32.extra', 'width': 'unsupported copy size',
        'wait': 'cp.async.wait_group', 'nc': 'an __ldg of what is no weight', 'align': 'misaligned address',
        'null': 'null or misaligned', 'hint': 'unsupported cache policy', 'count': 'source size exceeds',
        'shared-load': 'ld.global: shared address', 'shared-source': 'cp.async: shared source',
        'dst': 'outside the launch', 'src': 'null source', 'misaligned': 'source is not aligned',
    }
    for mode, message in bad.items():
        rejects(work, [app, mode], message, -signal.SIGABRT)
    marker = 'cuda_emu_ptx_translation_required\n'
    for text, reason in [
        ('asm("nop;");', 'expected ptx_traps.h'),
        (marker * 2, 'duplicate ptx_traps.h'),
        (marker + 'asm("nop;");', 'unmarked asm'),
        (marker + 'cuda_emu_ptx_asm("x.y;" ::: "cc");', 'x.y;: unexpected clobber'),
        (marker + 'cuda_emu_ptx_asm("x.y;" : "=t"(x));', 'x.y;: unsupported out'),
        (marker + 'cuda_emu_ptx_asm("x.y;" :: "r"(x)', 'incomplete inline asm'),
        (marker + 'cuda_emu_ptx_asm("x.y;" :: "r"(cuda_emu_ptx_asm("y;")));', 'nested asm'),
    ]:
        broken = work / 'broken.ii'
        broken.write_text(text)
        rejects(work, [*PASS, broken, '-o', work / 'unexpected.ii'], reason, 1)
    print('operand evaluation, ignored addresses, partial copies and fail-closed controls passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cxx')
    parser.add_argument('library', type=Path)
    parser.add_argument('optimization', choices=['0', '3'])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--tiny', action='store_true')
    mode.add_argument('--controls', action='store_true')
    mode.add_argument('--fixture', type=Path)
    options = parser.parse_args()
    options.optimization = '-O' + options.optimization
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    with tempfile.TemporaryDirectory(prefix='inline-ptx-') as folder:
        runner = controls if options.controls else tiny if options.tiny else replay
        runner(options, Path(folder))


if __name__ == '__main__':
    main()
