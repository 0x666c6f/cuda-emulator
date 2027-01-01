# SPDX-License-Identifier: Apache-2.0
"""The matrix products, row instructions and copies of PTX as nvcc's source has them, through tools/inline_ptx.py. check.py PART CXX OPT LIBRARY...

products   the 424 asm statements that a GB10 ran for tests/mma_forms, against its digests there
rows       the 91 of tests/mma_rows, the same way, and once more where the lanes that give no row have a place among the rows. Control: such lanes store there
pipeline   tiles by cp.async, ldmatrix, products, movmatrix and stmatrix: 120 kernels against gb10.txt, and what must not match
races      the pipeline under the race check: clean, and stopped where it waits too late
loads      ldmatrix with one or two matrices under the race check: no lane but those of its rows reads, so another may store at the other places
operands   the kernel of operands.cu, with what few kernels have as operands
names      which spellings the translator takes, and what it refuses

check.py digests CAPTURE writes the lines of gb10.txt."""
import contextlib
import hashlib
import importlib.util
import io
from itertools import product
import os
from pathlib import Path
import random
import resource
import runpy
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOOL = ROOT / 'tools' / 'inline_ptx.py'
FLAGS = ['-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}']
RACES = ['-DCUDA_EMU_SHARED_RACES', '-fno-lto', '-fsanitize=thread', '--param=tsan-distinguish-volatile=1', '-fno-builtin-memcpy', '-fno-builtin-memmove', '-fno-builtin-memset']  # of cuda_emulator::races
COPIES, PRODUCTS = ['ca 4', 'ca 8', 'ca 16', 'cg 16', 'cg partial'], ['f16', 'bf16', 'tf32', 's8 and s4', 'sparse', 'small floats', 'f64', 'b1']
KERNELS = [f'{c}, {ahead} ahead, {p}' for c in COPIES for ahead in range(3) for p in PRODUCTS]


def module(folder, name):
    spec = importlib.util.spec_from_file_location(f'{folder}_{name}', ROOT / 'tests' / folder / f'{name}.py')
    loaded = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / 'tests' / folder))
    sys.modules.pop('forms', None), sys.modules.pop('oracle', None)
    spec.loader.exec_module(loaded)
    sys.path.pop(0)
    return loaded


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], check=True, timeout=400, **more)


def build(work, name, source, *flags, change=None):
    cxx, opt, *libraries = sys.argv[2:]
    raw, low, report = (work / f'{name}.{end}' for end in ('raw.ii', 'ii', 'json'))
    run(cxx, *FLAGS, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', source, '-o', raw)
    if change:
        raw.write_text(change(raw.read_text()))
    run(sys.executable, '-IB', TOOL, raw, '-o', low, '--strict', '--report', report)
    run(cxx, *FLAGS, *flags, f'-O{opt}', '-c', low, '-o', work / f'{name}.o')
    run(cxx, '-pthread', work / f'{name}.o', *(Path(x).resolve() for x in libraries), '-o', work / name)
    return work / name


def lines(file):
    return [x for x in file.read_text().splitlines() if x and x[0] != '#']


def same(want, have, size):
    wrong = [f'{b}: a GB10 has {a.split()[0]}' for a, b in zip(want, have) if a != b]
    print('\n'.join(wrong[:20] + [f'{len(want)} digests of a GB10, {size} bytes, {len(wrong)} differ']))
    assert len(want) == len(have) and not wrong


def replay(work, folder, *flags):
    with contextlib.redirect_stdout(io.StringIO()) as kernels:
        runpy.run_path(str(ROOT / 'tests' / folder / 'forms.py'), run_name='__main__')
    (work / 'kernels.inc').write_text(kernels.getvalue())
    return build(work, 'replay', HERE / 'replay.cu', f'-I{work}', f'-I{ROOT / "tests" / folder}', *flags)


def products(work):
    program, checks = replay(work, 'mma_forms'), module('mma_forms', 'check')
    out, have, at = run(program, input=checks.text(checks.lines()).encode(), stdout=subprocess.PIPE).stdout, [], 0
    for name, s, first, count in checks.lines():
        f = checks.Name(name)
        size = count * (4 if (f.m, f.k, f.a) == (8, 4, 'f16') else 1) * f.m * f.n * f.bits(f.d) // 8
        have.append(f'{hashlib.sha256(out[at:at + size]).hexdigest()[:16]} {name} {s} {first} {count}')
        at += size
    assert at == len(out)
    same(lines(ROOT / 'tests/mma_forms/gb10.txt'), have, len(out))


def rows(work):
    program, checks, want = replay(work, 'mma_rows', '-DROWS'), module('mma_rows', 'check'), lines(ROOT / 'tests/mma_rows/gb10.txt')
    for more in [], ['near']:
        out = run(program, *more, stdout=subprocess.PIPE).stdout
        same(want, checks.digests(out), len(out))
    control = checks.digests(run(program, 'store', stdout=subprocess.PIPE).stdout)
    differ = {a.split()[1] for a, b in zip(control, want) if a != b}
    assert differ == {name for name in checks.TAKEN if name.startswith('stmatrix') and '.x4' not in name}, sorted(differ)
    print(f'a store by the lanes that give no row shows in the {len(differ)} instructions that have such lanes')


def digests(words, names=KERNELS):
    size = len(words) // len(names)
    assert size == 64 * 4096
    return [f'{hashlib.sha256(words[i * size:(i + 1) * size]).hexdigest()[:16]} {name}' for i, name in enumerate(names)]


# One fault in the PTX each, and the products that must notice it, and no other.
FAULTS = {'the bytes of B not turned': (('ldmatrix.sync.aligned.trans.m8n8.x4.shared::cta.b16', 'ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16'), {'tf32'}),
          'zeros behind another count': (('16, %2;', '16;'), None),
          'the other sparsity selector': (('%16, 1;', '%16, 0;'), {'sparse'}),
          'a sign that is not there': (('satfinite.s32.s8.u8.s32', 'satfinite.s32.s8.s8.s32'), {'s8 and s4'}),
          'another rounding': (('f64.f64.f64.f64.rm', 'f64.f64.f64.f64.rp'), {'f64'}),
          'another scale': (('%15, {2,1};', '%15, {3,1};'), {'small floats'}),
          'and for xor': (('b1.b1.s32.xor.popc', 'b1.b1.s32.and.popc'), {'b1'})}


def faulty(text):
    """each statement of FAULTS with its fault and without it. The program is told which one runs, so one compile has them all."""
    for i, (change, _) in enumerate(FAULTS.values()):
        assert text.count(change[0]) == 1, f'{change[0]}: {text.count(change[0])} times'
        at = text.index(change[0])
        start, end = text.rindex('cuda_emu_ptx_asm volatile(', 0, at), text.index(');', at) + 2
        right = text[start:end]
        text = f'{text[:start]}{{ if (fault({i})) {{ {right.replace(*change)} }} else {{ {right} }} }}{text[end:]}'
    return text


def pipeline(work):
    from concurrent.futures import ThreadPoolExecutor
    want = lines(HERE / 'gb10.txt')

    def words(program, name, *more):
        run(program, work / f'{name}.bin', *more)
        return (work / f'{name}.bin').read_bytes()

    right = words(build(work, 'right', HERE / 'pipeline.cu'), 'right')
    same(want, digests(right), len(right))
    run(work / 'right', work / 'early.bin', 'early')
    early, place = (work / 'early.bin').read_bytes(), KERNELS.index('cg 16, 1 ahead, f16')
    assert digests(early, KERNELS[place:place + 1])[0] != want[place]
    print('a wait for one group too few shows')
    program = build(work, 'faulty', HERE / 'pipeline.cu', '-DFAULTS', change=faulty)
    with ThreadPoolExecutor(3) as pool:  # every kernel in a process of its own for each fault, as one launch may leave something for a later one
        jobs = {what: pool.submit(words, program, f'fault{i}', i) for i, what in enumerate(FAULTS)}
    for what, (_, noticed) in FAULTS.items():
        differ = {a.split(' ', 1)[1] for a, b in zip(want, digests(jobs[what].result())) if a != b}
        expected = {k for k in KERNELS if (k.startswith('cg partial') if noticed is None else k.split(', ')[2] in noticed)}
        assert differ == expected, (what, sorted(differ ^ expected)[:5])
        print(f'{what}: {len(differ)} of {len(KERNELS)} kernels differ')


def operands(work):
    run(build(work, 'operands', HERE / 'operands.cu'), work / 'operands.bin')
    words = (work / 'operands.bin').read_bytes()
    have, want = hashlib.sha256(words).hexdigest(), lines(HERE / 'operands.txt')[0]
    print(f'{len(words)} bytes', 'as on a GB10' if have == want else f'have {have}, a GB10 has {want}')
    assert have == want


def races(work):
    program = build(work, 'races', HERE / 'pipeline.cu', *RACES)
    run(program, work / 'races.bin')
    same(lines(HERE / 'gb10.txt'), digests((work / 'races.bin').read_bytes()), (work / 'races.bin').stat().st_size)
    done = subprocess.run([program, work / 'early.bin', 'early'], stderr=subprocess.PIPE, text=True)
    assert done.returncode == -6 and 'destination of a cp.async in flight' in done.stderr, done.stderr
    print(done.stderr.strip()[:200])


# The forms of idle_loads.cu, and how many lanes give a row.
LOADS = [('ldmatrix.sync.aligned.m8n8.x1.shared.b16', 8), ('ldmatrix.sync.aligned.m8n8.x1.b16', 8), ('ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16', 8),
         ('ldmatrix.sync.aligned.m8n16.x1.shared.b8x16.b4x16_p64', 8), ('ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8', 16), ('ldmatrix.sync.aligned.m16n16.x1.trans.b8', 16),
         ('ldmatrix.sync.aligned.m8n8.x2.shared.b16', 16), ('ldmatrix.sync.aligned.m8n8.x2.trans.b16', 16), ('ldmatrix.sync.aligned.m8n16.x2.shared.b8x16.b6x16_p32', 16)]


def loads(work):
    draw, checks = random.Random(3), module('mma_rows', 'check')
    offsets = [16 * place for place in draw.sample(range(64), 32)]
    case = struct.pack('<32I', *offsets) + draw.randbytes(512 + 2048)
    (work / 'case.bin').write_bytes(case)
    want = b''.join(checks.expected(name, case)[:512] * (2 * (32 - rows)) for name, rows in LOADS)
    program = build(work, 'idle_loads', HERE / 'idle_loads.cu', *RACES)

    def start(order, *one):
        out = work / f'idle_loads.{order[0]}.{"".join(map(str, one))}'
        done = subprocess.run([program, work / 'case.bin', out, *map(str, one)], env={**os.environ, 'CUDA_EMU_WARP_ORDER': order}, stderr=subprocess.PIPE, text=True, timeout=60)
        return done, out

    for order in 'ascending', 'descending', 'seeded:17':
        done, out = start(order)
        assert done.returncode == 0 and out.read_bytes() == want, (order, done.returncode, done.stderr)
        for form, (name, rows) in enumerate(LOADS):
            for lane, behind in product((0, rows - 1), (0, 1)):
                done, _ = start(order, form, lane, behind)
                assert done.returncode == -6 and 'a data race in shared memory' in done.stderr, (name, order, lane, behind, done.returncode, done.stderr)
    print(f'{len(want) // 512} loads with a store at the place of a lane without a row, in 3 orders: the right registers and no race. At the first or last row each of {4 * len(LOADS)} stops')


def names(work):
    tool = runpy.run_path(str(TOOL))
    products_, rows_ = module('mma_forms', 'forms').names(), module('mma_rows', 'forms').names()
    every = {name: taken for name, _, taken in products_ + rows_}
    table, spelling = tool['TENSOR'], tool['spelling']
    assert {name: spelling(name) in table and table[spelling(name)] == name for name in every} == every
    assert set(table.values()) == {name for name in every if every[name]}
    draw = random.Random(1)
    for name in table.values():  # any order, as ptxas has it
        groups = tool['GROUP'].findall(name[name.index('.'):])
        at = [i for i, g in enumerate(groups) if not tool['ELEMENT'].fullmatch(g)]
        moved = draw.sample(at, len(at))
        other = [groups[moved[at.index(i)]] if i in at else g for i, g in enumerate(groups)]
        assert table[spelling('.'.join([name.split('.')[0]] + other))] == name

    def asm(template, *operands, out=()):
        side = lambda xs: ', '.join(f'"{k}"({v})' for k, v in xs)
        return f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{template};" : {side(out)} : {side(operands)});'

    four, r = '{%0,%1,%2,%3}', [('r', 'x')]
    d = [('=r', f'd[{i}]') for i in range(4)]
    f16, wide = 'mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16', 'mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e4m3.f32'
    sparse = 'mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32'
    load = 'ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16'
    cases = {'a good one': (asm(f'{f16} {{%0,%1}}, {{%2,%3,%4,%5}}, {{%6,%7}}, {{%8,%9}}', *r * 8, out=d[:2]), None),
             'a float for whole words': (asm(f'{f16} {{%0,%1}}, {{%2,%3,%4,%5}}, {{%6,%7}}, {{%8,%9}}', *r * 6, ('f', 'x'), ('f', 'x'), out=d[:2]), 'expected a register of r'),
             'no braces': (asm(f'{f16} %0, {{%2,%3,%4,%5}}, {{%6,%7}}, {{%8,%9}}', *r * 8, out=d[:2]), 'registers in braces'),
             'one operand short': (asm(f'{wide} {four}, {{%4,%5,%6,%7}}, {{%8,%9}}', *r * 6, out=d), 'wrong operand count'),
             'a destination twice': (asm(f'{wide} {{%0,%1,%2,%2}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%4,%5,%6,%7}}', *r * 6, out=d), 'duplicate destination'),
             'a selector in a register': (asm(f'{sparse} {four}, {{%4,%5,%6,%7}}, {{%8,%9,%10,%11}}, {{%4,%5,%6,%7}}, %12, %13', *r * 10, out=d), 'expected an immediate'),
             'a scaled factor in floats': (asm(f'mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {four}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%4,%5,%6,%7}}, '
                                               '%8, {0,0}, %9, {0,0}', *[('f', 'x')] * 4, *r * 2, out=d), 'expected a register of r'),
             'an address of 32 bits for all memory': (asm('ldmatrix.sync.aligned.m8n8.x1.b16 {%0}, [%1]', *r, out=d[:1]), 'expected initialized l register'),
             'an address by a name': (asm(f'{load} {{%0,%1}}, [tiles]', out=d[:2]), 'expected a register of r or l'),
             'an instruction of others': (asm('wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 %0', *r), 'unsupported opcode'),
             'a shape that sm_121a has not': (asm('mma.sp.sync.aligned.m16n8k64.row.col.f16.e4m3.e4m3.f16 %0', *r), 'unsupported opcode')}
    for what, (text, why) in cases.items():
        try:
            tool['translate'](text, True)
            said = None
        except tool['Refuse'] as error:
            said = str(error)
        assert (said is None) == (why is None) and (why or '') in (said or ''), (what, said)
    # The compiler has the last word on the number of registers.
    short = work / 'short.cu'
    short.write_text('#include "cuda_builtins.h"\n#include "ptx_traps.h"\nint main() { uint32_t d[2], x = 0; asm volatile("' + load.replace('x2', 'x4') + ' {%0,%1}, [%2];" : "=r"(d[0]), "=r"(d[1]) : "r"(x)); }\n')
    with contextlib.suppress(subprocess.CalledProcessError):
        build(work, 'short', short)
        raise SystemExit('two registers for four compiled')
    far = work / 'far.cu'
    far.write_text('#include "cuda_builtins.h"\n#include "ptx_traps.h"\nalignas(64) static char s[1 << 14];\nint main() { emu::shared_region(s, sizeof s); emu::run_grid({1,1,1}, {32,1,1}, 64, [] { uint32_t d, '
                   'x = (uint32_t)__cvta_generic_to_shared(s) + 64; asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(d) : "r"(x)); }); }\n')
    done = subprocess.run([build(work, 'far', far)], stderr=subprocess.PIPE, text=True)
    assert done.returncode == -6 and "outside the launch's shared memory" in done.stderr, done.stderr
    print(f'{len(table)} instructions in any order of their modifiers, {len(every) - len(table)} other names refused, {len(cases) - 1} statements refused, 2 stopped')


if __name__ == '__main__':
    if sys.argv[1] == 'digests':
        print('\n'.join(digests(Path(sys.argv[2]).read_bytes())))
    else:
        # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
        resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
        with tempfile.TemporaryDirectory(prefix='ptx-tensor-') as folder:
            {'products': products, 'rows': rows, 'pipeline': pipeline, 'races': races, 'loads': loads, 'operands': operands, 'names': names}[sys.argv[1]](Path(folder))
