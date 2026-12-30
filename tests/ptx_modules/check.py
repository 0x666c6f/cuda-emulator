# SPDX-License-Identifier: Apache-2.0
"""Kernels of PTX modules against a GB10. README.md says what each part holds.

check.py forms|launch|ahead|faults|stops CXX LIBRARY"""
import os
import resource
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import forms  # noqa: E402

FORMS = (HERE / 'forms.gb10.txt').read_text().splitlines()
LAUNCH = (HERE / 'launch.gb10.txt').read_text().splitlines()


def tool(root=ROOT):
    return f'{sys.executable} -IB {root / "tools/ptx_module.py"}'


def run(*command, ptx=None, **more):
    env = {k: v for k, v in os.environ.items() if k != 'CUDA_EMULATOR_PTX'}
    env.update(CXX=sys.argv[2], CUDA_EMULATOR_LIBRARY=str(Path(sys.argv[3]).resolve()), **({} if ptx is None else {'CUDA_EMULATOR_PTX': ptx}))
    return subprocess.run([str(c) for c in command], env=env, stdout=subprocess.PIPE, text=True, timeout=900, **more)


def program(work, name, *more):
    """A program of this folder, built as `nvcc launch.cpp -lcuda` builds it. Its command for modules is the one of the tool"""
    out = work / f'{name}{len(more)}'
    assert run(sys.executable, '-IB', ROOT / 'tools/emu_nvcc.py', '-std=c++20', '-O1', HERE / f'{name}.cpp', *more, '-lcuda', '-o', out).returncode == 0
    return out


def one_by_one(text):
    """The lines of run.cpp with the names of the kernels"""
    return [f'{name} {digest}' for (_, name, *_), digest in zip(forms.listing(), text.split(), strict=True)]


def differ(want, got):
    assert len(want) == len(got), (len(want), len(got))
    return {w.rsplit(None, 1)[0] if want is FORMS else w for w, g in zip(want, got) if w != g}


def forms_(work):
    (work / 'forms.ptx').write_text(forms.module())
    got = one_by_one(run(program(work, 'run'), work / 'forms.ptx', check=True).stdout)
    assert got == FORMS, [x for x in zip(FORMS, got) if x[0] != x[1]]
    print(f'{len(got)} kernels of one instruction or a few, each on {58 * 58 + 1500} numbers: the bytes of a GB10')


def launch(work):
    main = program(work, 'launch')
    for order in ('ascending', 'descending'):
        got = run('env', f'CUDA_EMU_BLOCK_ORDER={order}', main, HERE / 'module.ptx', check=True).stdout.splitlines()
        assert got == LAUNCH, [x for x in zip(LAUNCH, got) if x[0] != x[1]]
    print(f'{len(LAUNCH)} lines of a GB10')


def ahead(work):
    """The C++ of a module that is made before the program, and linked with it. No tool is needed when it runs."""
    subprocess.run([*tool().split(), HERE / 'module.ptx', '--strict', '-o', work / 'module.cpp'], check=True)
    assert run(sys.argv[2], '-std=c++17', '-O1', '-w', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}', '-ffp-contract=off', '-fno-strict-aliasing', '-DCUDA_EMU_ENABLE_TEXTURES', '-DCUDA_EMU_ENABLE_HALF_CLASSES',
               '-c', work / 'module.cpp', '-o', work / 'module.o').returncode == 0
    got = run(program(work, 'launch', work / 'module.o'), HERE / 'module.ptx', ptx='', check=True).stdout.splitlines()
    assert got == LAUNCH, [x for x in zip(LAUNCH, got) if x[0] != x[1]]
    print(f'{len(LAUNCH)} lines of a GB10 without a compiler at run time')


FAULTS = [  # what is wrong, the file, the change, and results that must not be those of a GB10. The others must stay
    ('a division by zero gives 0', 'emu/ptx_module.h', '!b ? T(-1) : std::is_signed_v<T> && b == T(-1) ? T(0 -', '!b ? T(0) : std::is_signed_v<T> && b == T(-1) ? T(0 -', {'div.u16', 'div.u32', 'div.s64'}, 6),
    ('a shift by the width does nothing', 'emu/ptx_module.h', 'by < 8 * sizeof v ? std::make_unsigned_t<T>(std', 'by <= 8 * sizeof v ? std::make_unsigned_t<T>(std', {'shl.b32', 'shl.b64'}, 2),
    ('a NaN keeps its bits in neg', 'emu/ptx_module.h', '> 0x7F800000u ? 0x7FFFFFFFu : turn', '> 0x7F800000u ? v : turn', {'neg.f32', 'abs.f32'}, 2),
    ('ltu is false for a NaN', 'tools/ptx_module.py', "'ltu': '!(a >= b)'", "'ltu': 'a < b'", {'setp.ltu.f32', 'setp.ltu.ftz.f32', 'setp.ltu.f64'}, 3),
    ('no sign from a short load', 'tools/ptx_module.py', 'load<{SIGNED[width] if ty[0] == "s" else', 'load<{SIGNED[width] if ty[0] == "x" else', {'memory.global', 'memory.shared', 'memory.local'}, 3),
    ('a mul and an add stay two operations', 'tools/ptx_module.py', 'n, m = fuse(f)', 'n, m = 0, 0', {'fused.add.f32', 'fused.add.f64', 'fused.add.f16', 'fused.subtract.f32', 'fused.guarded.f32'}, 90),
    ('a product with another use is fused', 'tools/ptx_module.py', 'taken, addend = {}, set(wrong)', 'taken, addend = {}, set()', {'fused.kept.f32', 'fused.kept.f64', 'fused.kept.f16', 'fused.ftz.f32'}, 60),
]


def faults(work):
    (work / 'forms.ptx').write_text(forms.module())
    main = program(work, 'run')

    def one(item):
        i, (what, file, old, new, must, most) = item
        tree = work / f'tree{i}'
        for folder in ('emu', 'tools'):
            shutil.copytree(ROOT / folder, tree / folder)
        text = (tree / file).read_text()
        assert text.count(old) == 1, (what, text.count(old))
        (tree / file).write_text(text.replace(old, new))
        bad = differ(FORMS, one_by_one(run(main, work / 'forms.ptx', ptx=tool(tree), check=True).stdout))
        assert must <= bad and len(bad) <= most, (what, sorted(bad))
        return f'{what}: {len(bad)} of {len(FORMS)} kernels differ'
    with ThreadPoolExecutor(3) as pool:
        print(*pool.map(one, enumerate(FAULTS)), sep='\n')


HEAD = '.version 9.0\n.target sm_121a\n.address_size 64\n'
BODY = '.reg .b32 %r<4>; .reg .b64 %d<4>; .reg .pred %p<2>; ld.param.u64 %d0, [out]; ld.param.u32 %r0, [n];'
STOPS = {  # a kernel, and what the program says. A GB10 has an exception for these, or the emulator lacks them
    'an instruction that is not there': ('vabsdiff4.u32.u32.u32.add %r1, %r0, %r0, %r0; st.global.u32 [%d0], %r1;', 'PTX that is not there: '),
    'an address that is not a multiple': ('st.global.u32 [%d0+2], %r0;', 'a store to an address that is not a multiple of its size'),
    'an index outside of a table': ('T: .branchtargets A, B; add.s32 %r1, %r0, 1; brx.idx %r1, T; A: add.s32 %r1, %r1, 1; B:', 'brx.idx: an index outside of its table'),
    'a shared address outside of the block': ('mov.b32 %r1, 90000; ld.shared.u32 %r2, [%r1]; st.global.u32 [%d0], %r2;', 'no place in the shared memory'),
}
RUNS = """#include <cuda.h>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
int main(int, char** v) {
  std::ifstream file(v[1]);
  const std::string text((std::istreambuf_iterator<char>(file)), {});
  CUdevice d; CUcontext c; CUmodule m; CUfunction f; CUdeviceptr p;
  if (cuInit(0) || cuDeviceGet(&d, 0) || cuDevicePrimaryCtxRetain(&c, d) || cuCtxSetCurrent(c) || cuMemAlloc(&p, 64)) return 2;
  if (const int e = cuModuleLoadData(&m, text.data())) return printf("load %d\\n", e), 0;
  if (cuModuleGetFunction(&f, m, "k")) return 3;
  int n = 2;
  void* a[] = {&p, &n};
  const int e = cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, nullptr, a, nullptr);
  int got = 0;
  cuMemcpyDtoH(&got, p, 4);
  printf("launch %d: %d\\n", e, got);
}
"""


def stops(work):
    (work / 'runs.cpp').write_text(RUNS)
    main = work / 'runs'
    assert run(sys.executable, '-IB', ROOT / 'tools/emu_nvcc.py', work / 'runs.cpp', '-lcuda', '-o', main).returncode == 0
    entry = lambda body: f'{HEAD}.visible .entry k(.param .u64 out, .param .u32 n) {{ {BODY} {body} ret; }}\n'
    file = work / 'k.ptx'

    def ask(text, ptx=None):
        file.write_text(text)
        r = run(main, file, ptx=ptx, stderr=subprocess.PIPE, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (1, 1)))
        return r.returncode, r.stdout.strip(), r.stderr
    assert ask(entry('st.global.u32 [%d0], %r0;'))[:2] == (0, 'launch 0: 2')
    assert ask(entry('st.global.u32 [%d0], %r0;'), '')[:2] == (0, 'launch 801: 0'), 'no command for modules'
    # An instruction that no thread comes to does not stop the others
    assert ask(entry('setp.eq.u32 %p1, %r0, 7; @!%p1 bra OVER; vabsdiff4.u32.u32.u32.add %r1, %r0, %r0, %r0; OVER: st.global.u32 [%d0], %r0;'))[:2] == (0, 'launch 0: 2')
    for what, (body, says) in STOPS.items():
        code, _, error = ask(entry(body))
        assert code == -6 and says in error, (what, code, error)
    code, _, error = ask(entry('st.global.u32 [%d0], %r0;').replace('ret;', 'ret'))
    assert code and 'ptx_module.py' in error, (code, error)
    assert ask('no PTX')[:2] == (0, 'load 200')
    print(f'{len(STOPS)} kernels stop with their reason, and so do a text that is no PTX and a module without the tool')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='ptx-modules-') as folder:
        {'forms': forms_, 'launch': launch, 'ahead': ahead, 'faults': faults, 'stops': stops}[sys.argv[1]](Path(folder))
