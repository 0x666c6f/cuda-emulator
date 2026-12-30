"""CUDA's own <cuda/ptx> behind nvcc.h, and the simple statements in it without that header. README.md says what each part holds.

check.py plain|clusters|layouts|faults|statements CXX OPT LIBRARY
check.py header CXX OPT LIBRARY LIBCUDACXX    the functions of the header itself, from the toolkit's include/cccl"""
import hashlib
import os
import re
import resource
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}']
# What one GB10 (sm_121a, CUDA 13.5) wrote on 29 December 2026, twice the same: bytes and SHA-256
GB10 = {'clusters': (2105952, '44498801021291a9be692411543264adfb7f98a69abf8207264b0972fa7756d1'),
        'layouts': (2162688, '08ee6afb28b6243339648bfc802381a16ea5b509a03be69a7f2b13424b37e441'),
        'plain': (1050624, 'ce5b8bee3c21741a0df05d7ec7102fdb59cc64d88593458a650897a1a84b9965'), 'header': (65792, 'ec13042487064e09dd26701f680ec6107464ed4a4282c9435448984e076fa2da')}
FAULTS = {
    'plain': {'an elected lane that is not the lowest': ('elect.sync _|p, %1; selp.b32 %0, 1, 0, p;', 'elect.sync _|p, %1; selp.b32 %0, 0, 1, p;'), 'half of the bytes stored': ('"st.global" "" ".b64 [%0], %1"', '"st.global" "" ".b32 [%0], %1"'),
              'the other block of the pair': ('"clusterid.x"', '"clusterid.y"')},
    'clusters': {'work that is another cluster\'s': ('"=r"(z), "=r"(none)', '"=r"(none), "=r"(z)')},
    'layouts': {'the other layout': ('mbarrier.init.layout::v1.shared.b64 [%0], %1;"', 'mbarrier.init.layout::v0.shared.b64 [%0], %1;"'), 'more arrivals than layout v1 counts': ('256, 510, 511}', '256, 510, 512}'),
                'a report that nobody made': ('keep(done | seen << 1 | value << 2)', 'keep(done | !seen << 1 | value << 2)')},
    'header': {'another reduction': ('red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.max.u32', 'red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.min.u32'),
               'a field of the map that stays': ('tensormap.replace.tile.box_dim.shared::cta.b1024.b32', 'tensormap.replace.tile.element_stride.shared::cta.b1024.b32')},
}


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=300, **more)


def written(work, part, changes=()):
    """What the program of this part writes, or what it says when it stops."""
    cxx, opt, library, *libcudacxx = sys.argv[2:]
    source, more, strict = HERE / f'{part}.cu', [], ['--strict']
    if part == 'header':  # a statement that is refused stops only when it runs: the header has many of other devices
        source, more, strict = HERE / 'replay.cu', ['-include', 'nvcc.h', '-isystem', libcudacxx[0]], []
    raw, low, out = work / 'raw.ii', work / 'low.ii', work / 'out'
    run(cxx, *FLAGS, *more, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', source, '-o', raw, check=True)
    text = raw.read_text()
    for old, new in changes:
        assert old in text, old
        text = text.replace(old, new)
    raw.write_text(text)
    run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', raw, '-o', low, '--report', work / 'report.json', *strict, check=True)
    run(cxx, *FLAGS, f'-O{opt}', '-c', low, '-o', work / 'low.o', check=True)
    run(cxx, '-pthread', work / 'low.o', Path(library).resolve(), '-o', work / 'program', check=True)
    result = []
    for order in ('ascending', 'descending', 'seeded:3'):
        done = run(work / 'program', out, stdout=subprocess.DEVNULL, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order}, stderr=subprocess.PIPE, text=True)
        result.append((order, out.read_bytes() if not done.returncode else done.stderr))
    return result


def replay(work, part):
    for order, data in written(work, part):
        assert isinstance(data, bytes), data
        assert (len(data), hashlib.sha256(data).hexdigest()) == GB10[part], (order, len(data), hashlib.sha256(data).hexdigest())
        print(f'{order}: {len(data)} bytes, as on a GB10')


def faults(work, part):
    for i, (what, change) in enumerate(FAULTS[part].items()):
        (work / str(i)).mkdir()
        _, data = written(work / str(i), part, [change])[0]
        assert 'cuda_emu: ' in data if isinstance(data, str) else hashlib.sha256(data).hexdigest() != GB10[part][1], what
        print(f'{what}: {data.strip() if isinstance(data, str) else "shows"}')


def statements(_):
    """Every statement of the header that ptxas takes for an sm_121a, and which of them the translator has."""
    tool = runpy.run_path(str(ROOT / 'tools/inline_ptx.py'))
    count = {'+': 0, '-': 0}
    for line in (HERE / 'statements.txt').read_text().splitlines():
        mark, kinds, text = line.split(' ', 2)
        n = len(kinds.strip('.'))
        outputs = [i for i in range(n) if kinds[i].isupper()]
        ends = [', '.join(f'"{"=" * (i in outputs)}{kinds[i].lower()}"({"128" if kinds[i] == "n" else "x"})' for i in range(n) if (i in outputs) == out) for out in (True, False)]
        try:
            tool['translate'](f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{text}" : {ends[0]} : {ends[1]});', True)
            said = '+'
        except tool['Refuse'] as error:
            said = '-'
        assert said == mark, line
        count[mark] += 1
    print(f'{sum(count.values())} statements that an sm_121a has: {count["+"]} taken, {count["-"]} refused')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix='cuda-ptx-') as folder:
        what, work = sys.argv[1], Path(folder)
        if what == 'statements':
            statements(work)
        elif what == 'faults':
            for part in ('plain', 'clusters', 'layouts'):
                (work / part).mkdir()
                faults(work / part, part)
        else:
            replay(work, what)
            if what == 'header':
                (work / 'faults').mkdir()
                faults(work / 'faults', 'header')
