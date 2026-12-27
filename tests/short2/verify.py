"""Run python3 -IB tests/short2/verify.py with GNU C++17. No toolkit required."""
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / 'emu'
ON = '-DSPARKPLUG_EMU_SHORT2'
OTHER = '-DSPARKPLUG_EMU_MAKE_UINT4'


def verify(tmp):
    flags = ['g++', '-std=c++17', '-O3', '-Wall', '-Wextra', '-Werror', '-ffp-contract=off',
             '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-I', tmp, '-I', CORE, '-I', CORE / 'include']
    check = HERE / 'check.cpp'
    exe = tmp / 'check'
    own = tmp / 'caller.cpp'
    own.write_text('#include "cuda_emu.h"\nstruct short2 { short x, y; };\n'
                   'short2 make_short2(short x, short y) { return {x, y}; }\n')

    def refuse(source, switches, *errors):
        p = subprocess.run([*flags, *switches, '-fsyntax-only', source], env=dict(os.environ, LC_ALL='C'),
                           capture_output=True, text=True)
        if p.returncode != 1 or not all('error: ' + msg in p.stderr for msg in errors):
            raise SystemExit(f'wrong refusal for {source} {switches}: {p.stderr}')

    for switches in ([], [OTHER]):
        refuse(check, switches, "'short2' was not declared", "'make_short2' was not declared")
    subprocess.run([*flags, '-fsyntax-only', own], check=True)
    refuse(own, [ON], "redefinition of 'struct short2'")
    print('both names disabled by default and with MAKE_UINT4 alone, caller definitions accepted only when off')

    def build(*extra):
        subprocess.run([*flags, ON, *extra, check, '-o', exe], check=True)

    for switches in ([], [OTHER]):
        build(*switches)
        subprocess.run([exe], check=True)
    header = (CORE / 'cuda_emu.h').read_text()

    def fault(old, new):
        if header.count(old) != 1:
            raise SystemExit(f'ambiguous fault site: {old}')
        (tmp / 'cuda_emu.h').write_text(header.replace(old, new))

    fault('alignas(4) short2', 'alignas(2) short2')
    refuse(check, [ON], 'static assertion failed')
    fault('make_short2(short x, short y) { return {x, y}; }', 'make_short2(short x, short y) { return {y, x}; }')
    build()
    p = subprocess.run([exe], capture_output=True, text=True)
    if (p.returncode, p.stderr) != (1, '(-32768, 32767) expected 7fff8000, got 80007fff\n'):
        raise SystemExit(f'unexpected swap result: {p.returncode} {p.stderr}')
    print('detected alignment and lane-order faults')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as work:
        verify(Path(work))
