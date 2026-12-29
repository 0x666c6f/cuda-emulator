"""Bulk copies, bulk reductions and the transactions of an mbarrier through tools/inline_ptx.py. README.md says what each part holds.

check.py PART CXX OPT LIBRARY…    states, copies, reductions, cluster: against the GB10's digests in gb10.txt, in three orders of the blocks
                                  faults: one change in the PTX each, which must show
                                  names, stops, races
check.py digests FOLDER           the lines of gb10.txt from what replay wrote there"""
import hashlib
import os
import re
import resource
import runpy
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}']
RACES = ['-DCUDA_EMU_SHARED_RACES', '-fno-lto', '-fsanitize=thread', '--param=tsan-distinguish-volatile=1', '-fno-builtin-memcpy', '-fno-builtin-memmove', '-fno-builtin-memset']  # of cuda_emulator::races
REDUCED = re.findall(r'X\(\d+, "([\w.]+)", (\d+)\)', (HERE / 'replay.cu').read_text())
SENT = re.findall(r'X\(\d+, "([\w.]+)"\)', (HERE / 'replay.cu').read_text())
PARTS = ['states', 'copies', 'reductions', 'cluster']


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=300, **more)


def built(work, name, source, *flags, changes=()):
    cxx, opt, *libraries = sys.argv[2:]
    raw, low = work / f'{name}.raw.ii', work / f'{name}.ii'
    run(cxx, *FLAGS, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / source, '-o', raw, check=True)
    text = raw.read_text()
    for old, new in changes:
        assert old in text, old
        text = text.replace(old, new, 1)
    raw.write_text(text)
    run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', raw, '-o', low, '--strict', check=True)
    run(cxx, *FLAGS, *flags, f'-O{opt}', '-c', low, '-o', work / f'{name}.o', check=True)
    run(cxx, '-pthread', work / f'{name}.o', *(Path(x).resolve() for x in libraries), '-o', work / name, check=True)
    return work / name


def pieces(part, data):
    """{name: bytes}: each operation of its own."""
    if part == 'reductions':
        # As pairs() of replay.cu makes them: the special numbers with each other, 40,000 drawn pairs, and for 16 bits three of the special ones with every number, 29 with one in seven
        width = {'4': 4, '8': 8, '16': 2, '17': 2, '32': 4, '64': 8}
        count = {k: 40000 + (81 if int(k) < 16 else 1024) + (2 * (3 * 65536 + 29 * 9363) if w == 2 else 0) for k, w in width.items()}
        lengths = {k: -(-count[k] * width[k] // 4096) * 4096 for k in width}
        out, at = {}, 0
        for name, kind in REDUCED:
            out[name], at = data[at:at + lengths[kind]], at + lengths[kind]
        assert at == len(data), (at, len(data))
        return out
    if part == 'cluster':
        size = len(data) // len(SENT)
        return {name: data[i * size:(i + 1) * size] for i, name in enumerate(SENT)}
    return {'all': data}


def digests(part, data):
    return [f'{hashlib.sha256(v).hexdigest()[:16]} {part} {k}' for k, v in pieces(part, data).items()]


def recorded(part):
    return [x for x in (HERE / "gb10.txt").read_text().splitlines() if x[0] != "#" and x.split()[1] == part]


def output(program, part, work, order='ascending'):
    out = work / f'{part}.out'
    done = run(program, part, out, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order}, stderr=subprocess.PIPE, text=True)
    return out.read_bytes() if done.returncode == 0 else done.stderr


def replay(work, part):
    program = built(work, 'replay', 'replay.cu')
    want = recorded(part)
    assert want
    for order in ('ascending', 'descending', 'seeded:3'):
        data = output(program, part, work, order)
        assert isinstance(data, bytes), data
        wrong = [f'{b}: a GB10 has {a.split()[0]}' for a, b in zip(want, digests(part, data)) if a != b]
        print('\n'.join(wrong + [f'{order}: {len(want)} digests of a GB10, {len(data)} bytes, {len(wrong)} differ']))
        assert not wrong


# The part that it is of, and the change
FAULTS = {
    'a source that is not waited for': ('copies', ('cp.async.bulk.wait_group.read 0;', 'cp.async.bulk.wait_group.read 1;')),
    'bytes that the mask leaves out': ('copies', ('bulk_group.cp_mask [%0], [%1], %2, %3;', 'bulk_group [%0], [%1], %2;')),
    'another place in the source': ('copies', ('[%1+32]', '[%1+16]')),
    'signed for unsigned': ('reductions', ('"min.s32"', '"min.u32"')),
    'FP16 for BF16': ('reductions', ('"add.noftz.bf16"', '"add.noftz.f16"')),
    'completed for expected': ('states', ('mbarrier.expect_tx.relaxed.cta', 'mbarrier.complete_tx.relaxed.cta')),
    'an arrival that does not drop out': ('states', ('arrive_drop.relaxed.cta', 'arrive.relaxed.cta')),
    'a multicast to its own block': ('cluster', ('multicast::cluster.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2], %3;', 'mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];')),
    'too few bytes expected': ('cluster', ('_, [%0], 256;', '_, [%0], 240;')),
    'another reduction between blocks': ('cluster', ('"max.u32" " [%0], [%1], 256', '"min.u32" " [%0], [%1], 256')),
}


def faults(work):
    def result(i, part, change):
        (work / str(i)).mkdir()
        return output(built(work, f'fault{i}', 'replay.cu', changes=[change]), part, work / str(i))
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda x: result(x[0], *x[1]), enumerate(FAULTS.values())))
    for (what, (part, _)), data in zip(FAULTS.items(), results):
        if isinstance(data, bytes):
            wrong = [b.split()[2] for a, b in zip(recorded(part), digests(part, data)) if a != b]
            assert wrong, what
            print(f'{what}: shows in {", ".join(wrong)}')
        else:
            assert 'cuda_emu: ' in data, data
            print(f'{what}: stops, {data.strip().split(" (block")[0]}')


def names(work):
    tool = runpy.run_path(str(ROOT / 'tools/inline_ptx.py'))
    good, every = set((HERE / 'names.txt').read_text().split()), runpy.run_path(str(HERE / 'forms.py'))['statements']()
    assert good < set(every)
    for name, args in every.items():
        order, result = [], re.match(r'%[rl]\d', args) and re.match(r'mbarrier\.(arrive|pending)', name) and args[:3]

        def number(m):
            if m[0][1] == 'p':
                return m[0][1:]
            if m[0] not in order:
                order.append(m[0])
            return f'%{order.index(m[0])}'
        text = re.sub(r'%[hrlp]\d', number, args)
        local = '.reg .pred p1; ' if 'p1' in text else ''
        ends = [', '.join(f'"{"=" * (x == result)}{x[1]}"(x)' for x in order if (x == result) == out) for out in (True, False)]
        try:
            tool['translate'](f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{{ {local}{name} {text}; }}" : {ends[0]} : {ends[1]});', True)
            said = None
        except tool['Refuse'] as error:
            said = str(error)
        assert (said is None) == (name in good), (name, said)
    print(f'{len(good)} names taken as by ptxas, {len(every) - len(good)} refused')


ALIGNED = 'a bulk copy: a shared address that is not a multiple of 16'
OUTSIDE = "bulk or mbarrier: an address outside the block's shared memory"
STOPS = {0: None, 2: 'a bulk copy of bytes that are no multiple of 16', 3: ALIGNED, 4: 'a bulk copy: a global address that is null or not a multiple of 16', 5: 'a bulk copy: a shared address in place of a global one',
         6: OUTSIDE, 7: '__cluster_map_shared_rank to a block that the cluster does not have', 8: 'an mbarrier instruction on a word that mbarrier.init has not set up', 9: 'an mbarrier that waits for more than 1048575 bytes',
         10: 'mbarrier.arrive.shared::cta.b64: invalid shared object, count or phase', 11: 'what they wait for never comes', 12: 'a thread ends with a cp.async.bulk to global memory it never waited for',
         13: 'a thread ends with a cp.async.bulk to global memory it never waited for', 14: 'mbarrier.inval while a bulk copy to the mbarrier is on its way', 15: 'cp.async.bulk.ignore_oob ignores up to 15 bytes',
         16: 'a bulk copy: a shared address in place of a global one', 17: 'st.async or red.async: an address that is not a multiple of the size', 18: None, 19: None, 20: None, 21: None, 22: None}


def stopped(program, table):
    for number, words in table.items():
        done = run(program, number, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert (done.returncode == 0 and 'done' in done.stdout) if words is None else done.returncode == -6 and words in done.stderr, (number, done)
    print(f'{sum(w is not None for w in table.values())} cases stopped, each with its words, {sum(w is None for w in table.values())} did not')


def stops(work):
    stopped(built(work, 'stops', 'stops.cu'), STOPS)


def races(work):
    stopped(built(work, 'stops', 'stops.cu', *RACES), {0: None, 1: 'of the destination of a cp.async.bulk in flight', 2: 'a bulk copy of bytes that are no multiple of 16', 12: 'the race check does not know bulk copies to global memory', 17: 'st.async or red.async: an address that is not a multiple of the size', 19: None, 20: None, 22: 'the race check does not know reductions in shared memory', 23: 'a data race in shared memory'})


if __name__ == '__main__':
    if sys.argv[1] == 'digests':
        print('\n'.join(line for part in PARTS for line in digests(part, (Path(sys.argv[2]) / part).read_bytes())))
    else:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        with tempfile.TemporaryDirectory(prefix='ptx-bulk-') as folder:
            part = sys.argv[1]
            replay(Path(folder), part) if part in PARTS else {'faults': faults, 'names': names, 'stops': stops, 'races': races}[part](Path(folder))
