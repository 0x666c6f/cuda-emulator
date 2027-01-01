# SPDX-License-Identifier: Apache-2.0
"""A program whose device code nvcc made, against a GB10. README.md says what each part holds.

check.py container|apart|refused CXX LIBRARY
check.py nvcc CXX LIBRARY NVCC"""
import os
import resource
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WANT = (HERE / 'gb10.txt').read_text().splitlines()
PTX = (HERE / 'kernels.ptx').read_bytes()


def run(*command, **more):
    env = {k: v for k, v in os.environ.items() if not k.startswith('CUDA_EMULATOR_')}
    env.update(CXX=sys.argv[2], CUDA_EMULATOR_LIBRARY=str(Path(sys.argv[3]).resolve()), **more.pop('also', {}))
    return subprocess.run([str(c) for c in command], env=env, stdout=subprocess.PIPE, text=True, timeout=600, **more)


def container(texts):
    """nvcc's container of device code: a head, and for each text (kind, architecture, bytes) an entry with a head of 80 bytes"""
    body = b''
    for kind, arch, text in texts:
        text += b'\0' * (8 - len(text) % 8)
        body += struct.pack('<HHIQIIHHIQQQQQ', kind, 0x101, 80, len(text), 0, 64, 5, 9, arch, 0, 0x100011, 0, 0, 0).ljust(80, b'\0') + text
    return struct.pack('<IHHQ', 0xBA55ED50, 1, 16, len(body)) + body


def built(work, sources):
    """A program of sources for the host, and of containers under a name and in a section"""
    objects = []
    for i, x in enumerate(sources):
        if isinstance(x, tuple):
            name, section, data = x
            words = struct.unpack(f'<{len(data) // 8}Q', data)
            x = work / f'container{i}.cpp'
            place = f'__attribute__((section("{section}"), used, aligned(256)))'
            x.write_text(f'extern "C" {{ extern const unsigned long long {name}[]; {place} const unsigned long long {name}[] = {{' + ','.join(f'{w}ull' for w in words) + '}; }\n')
        objects.append(work / f'{i}.o')
        assert run(sys.argv[2], '-std=c++17', '-O1', '-w', '-U_FORTIFY_SOURCE', f'-I{ROOT / "emu/include"}', '-c', x, '-o', objects[-1]).returncode == 0
    return objects


def linked(objects, out, **more):
    return run(sys.executable, '-IB', ROOT / 'tools/emu_nvcc.py', *objects, '-o', out, stderr=subprocess.PIPE, **more)


def program(work, data):
    return linked(built(work, [HERE / 'stubs.cpp', ('container', '.nv_fatbin', data)]), work / 'program')


def compare(program_, want=WANT):
    for order in ('ascending', 'descending'):
        got = run('env', f'CUDA_EMU_BLOCK_ORDER={order}', program_, check=True).stdout.splitlines()
        assert got == want, [x for x in zip(want, got) if x[0] != x[1]] or (len(want), len(got))
    print(f'{len(want)} lines of a GB10')


def container_(work):
    older = PTX.replace(b'{10, 0', b'{11, 0').replace(b'sm_121a', b'sm_90')  # for another device, so the program must not take it
    done = program(work, container([(1, 90, older), (1, 121, PTX), (2, 121, b'\x7fELF, code of a GPU')]))
    assert done.returncode == 0, done.stderr
    compare(work / 'program')


def apart(work):
    """Two sources that use each other's device code, one of them in an archive"""
    one = lambda name: container([(1, 121, (HERE / f'apart/{name}.ptx').read_bytes())])
    # A container and its host code are one object with nvcc, so they are put together here
    for i, name in enumerate(('first', 'second')):
        place = work / name
        place.mkdir()
        parts = built(place, [HERE / f'apart/{name}.cpp', (f'{name}_code', '__nv_relfatbin', one(name))])
        assert run(sys.argv[2], '-r', '-nostdlib', *parts, '-o', work / f'{name}.o').returncode == 0
    assert run('ar', 'rcs', work / 'libsecond.a', work / 'second.o').returncode == 0
    done = linked([work / 'first.o', f'-L{work}', '-lsecond'], work / 'program')
    assert done.returncode == 0, done.stderr
    compare(work / 'program', (HERE / 'apart/gb10.txt').read_text().splitlines())
    done = linked([work / 'first.o'], work / 'half')
    assert done.returncode == 1 and 'no source defines' in done.stderr and '_Z5twicei' in done.stderr, done


def refused(work):
    say = {}
    for name, texts in {'only code of the GPU': [(2, 121, b'\x7fELF')], 'compressed': [(1, 121, b'\x28\xb5\x2f\xfd and so on')], 'a later device': [(1, 200, PTX)],
                        'a kernel that is not there': [(1, 121, PTX.replace(b'_Z5largePi', b'_Z5otherPi'))]}.items():
        done = program(work, container(texts))
        assert done.returncode == 0, done.stderr
        got = run(work / 'program', stderr=subprocess.PIPE, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (1, 1)))
        assert got.returncode == -6 and not got.stdout, (name, got)
        say[name] = got.stderr
    assert '-gencode' in say['only code of the GPU'] and '-no-compress' in say['compressed'] and '-gencode' in say['a later device'] and 'does not have' in say['a kernel that is not there'], say
    for words, reason in (([], 'needs CUDA_EMULATOR_NVCC'),):
        done = run(sys.executable, '-IB', ROOT / 'tools/emu_nvcc.py', *words, '-c', HERE / 'kernels.cu', '-o', work / 'k.o', stderr=subprocess.PIPE, also={'CUDA_EMULATOR_DEVICE_CODE': 'nvcc'})
        assert done.returncode == 1 and reason in done.stderr, done.stderr
    print('four objects and a command line are refused with their reasons')


def nvcc(work):
    also = {'CUDA_EMULATOR_DEVICE_CODE': 'nvcc', 'CUDA_EMULATOR_NVCC': sys.argv[4]}
    assert run(sys.executable, '-IB', ROOT / 'tools/emu_nvcc.py', '-std=c++17', HERE / 'kernels.cu', '-o', work / 'program', also=also).returncode == 0
    compare(work / 'program')
    assert run(sys.executable, '-IB', ROOT / 'tools/emu_nvcc.py', '-std=c++17', '-rdc=true', HERE / 'apart/first.cu', HERE / 'apart/second.cu', '-o', work / 'apart', also=also).returncode == 0
    compare(work / 'apart', (HERE / 'apart/gb10.txt').read_text().splitlines())


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='nvcc-objects-') as folder:
        {'container': container_, 'apart': apart, 'refused': refused, 'nvcc': nvcc}[sys.argv[1]](Path(folder))
