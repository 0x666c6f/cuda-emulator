"""tex and tld4 as inline PTX against a GB10. README.md says what each part holds.

check.py reads|faults|stops|statements CXX OPT LIBRARY"""
import hashlib
import os
import resource
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import make  # noqa: E402

FLAGS = ['-std=c++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', '-DCUDA_EMU_ENABLE_TEXTURES', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}', f'-I{HERE}']
# What one GB10 (sm_121a, CUDA 13.5) wrote on 29 December 2026, twice the same: bytes and SHA-256
GB10 = (38707200, '4a995822c7bf1a0424d6689bd6433970920b70b391e6d10d64988753146cc7c1')
FAULTS = {'another component of the texels': ('tld4.g.2d', 'tld4.b.2d'), 'one level further': ('"f"(q.level)', '"f"(q.level + 1)'), 'one derivative for the other': ('q.dy[0]', 'q.dx[0]'), 'the next layer': ('"r"(q.layer), "f"(q.x)', '"r"(q.layer + 1), "f"(q.x)'),
          'FP16 cut off': ('WAY == 3 ? h[i]', 'WAY == 3 ? h[i] & 0xFFFE')}
READ = '{%0, %1, %2, %3}, [%4, {%5, %6}]'
STOPS = {  # and the words
    f'tex.2d.v4.f32.f32 {READ}': '', f'tex.a1d.v4.f32.f32 {{%0, %1, %2, %3}}, [%4, {{1, %5}}]': 'another number of dimensions', f'tex.3d.v4.f32.f32 {{%0, %1, %2, %3}}, [%4, {{%5, %6, %6, %6}}]': 'another number of dimensions',
}


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=400, **more)


def build(work, changes=(), more=''):
    cxx, opt, library = sys.argv[2:]
    (work / 'reads.inc').write_text(make.source())
    (work / 'program.cu').write_text((HERE / 'reads.cu').read_text().replace('"../', f'"{ROOT}/tests/') + more)
    raw, low = work / 'raw.ii', work / 'low.ii'
    run(cxx, *FLAGS, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', work / 'program.cu', '-o', raw, check=True)
    text = raw.read_text()
    for old, new in changes:
        assert old in text, old
        text = text.replace(old, new)
    raw.write_text(text)
    run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', raw, '-o', low, '--strict', check=True)
    run(cxx, *FLAGS, f'-O{opt}', '-c', low, '-o', work / 'low.o', check=True)
    run(cxx, '-pthread', work / 'low.o', Path(library).resolve(), '-ldl', '-o', work / 'program', check=True)
    return work / 'program'


def written(program, work, *more, order='ascending'):
    done = run(program, work / 'out', *more, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order}, stderr=subprocess.PIPE, text=True)
    return done.stderr if done.returncode else (work / 'out').read_bytes()


def reads(work):
    program = build(work)
    for order in ('ascending', 'descending', 'seeded:3'):
        data = written(program, work, order=order)
        assert isinstance(data, bytes), data
        assert (len(data), hashlib.sha256(data).hexdigest()) == GB10, (order, len(data), hashlib.sha256(data).hexdigest())
        print(f'{order}: {len(data)} bytes, as on a GB10')


def faults(work):
    for what, change in FAULTS.items():
        data = written(build(work, [change]), work)
        assert isinstance(data, bytes) and hashlib.sha256(data).hexdigest() != GB10[1], what
        print(f'{what}: shows')


def stops(work):
    """A read of a 2D array by a name that does not fit it, and one of a texture that does not live."""
    kernels = ''.join(f'__global__ void stop{i}(cudaTextureObject_t t, float* out) {{ float f[4]; asm volatile("{text};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(0.5f), "f"(0.5f)); out[threadIdx.x] = f[0]; }}\n' for i, text in enumerate(STOPS))
    names = ', '.join(f'stop{i}' for i in range(len(STOPS)))
    more = ('\n#undef main\n' + kernels + 'int main(int argc, char** argv) {\n  Case c = {};\n  int number = 0;\n  while ((c = make_case(number)).op != T2D || c.resource != 0) ++number;\n  Object o = make(c, number);\n  Gpu<float> out(32);\n'
            f'  void (*const kernels[])(cudaTextureObject_t, float*) = {{{names}}};\n  launch(1, 32, 1, 64, kernels[atoi(argv[1])], argc > 2 ? o.id + 1000 : o.id, out.p);\n  release(o, number);\n}}\n')
    program = build(work, [('int main(int argc, char** argv) {\n  FILE*', 'int main_of_reads(int argc, char** argv) {\n  FILE*')], more)
    for i, words in enumerate(STOPS.values()):
        done = run(program, i, capture_output=True, text=True)
        assert bool(done.returncode) == bool(words) and words in done.stderr, (i, done.stderr)
    done = run(program, 0, 'gone', capture_output=True, text=True)
    assert done.returncode and 'does not live' in done.stderr, done.stderr
    print(f'{len(STOPS)} calls stop, and one does not')


def statements(_):
    """Every tex, tld4 and txq that ptxas takes for an sm_121a, and which of them the translator has."""
    tool = runpy.run_path(str(ROOT / 'tools/inline_ptx.py'))
    count = {'+': 0, '-': 0}
    for line in (HERE / 'statements.txt').read_text().splitlines():
        mark, kinds, text = line.split(' ', 2)
        ends = [', '.join(f'"{"=" * k.isupper()}{k.lower()}"(x)' for k in kinds if k.isupper() == out) for out in (True, False)]
        try:
            tool['translate'](f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{text}" : {ends[0]} : {ends[1]});', True)
            said = '+'
        except tool['Refuse']:
            said = '-'
        assert said == mark, line
        count[mark] += 1
    print(f'{sum(count.values())} statements that an sm_121a has: {count["+"]} taken, {count["-"]} refused')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix='ptx-texture-') as folder:
        {'reads': reads, 'faults': faults, 'stops': stops, 'statements': statements}[sys.argv[1]](Path(folder))
