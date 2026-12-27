"""Run python3 -IB tests/longlong_as_double/verify.py with GNU C++17."""
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / 'emu'
ON = '-DSPARKPLUG_EMU_LONGLONG_AS_DOUBLE'
OTHER = '-DSPARKPLUG_EMU_INT_AS_FLOAT'
NAME = '__longlong_as_double'


def verify(tmp):
    flags = ['g++', '-std=c++17', '-O3', '-Wall', '-Wextra', '-Werror', '-ffp-contract=off',
             '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-I', tmp, '-I', CORE, '-I', CORE / 'include']
    exe = tmp / 'check'
    check = HERE / 'check.cpp'
    own = tmp / 'caller.cpp'
    own.write_text('#include "cuda_builtins.h"\ndouble __longlong_as_double(long long) { return 1; }\n')
    for source, switches, diagnostic in [
        (check, [], 'not declared'), (check, [OTHER], 'not declared'),
        (own, [], None), (own, [ON], 'redefinition')]:
        p = subprocess.run([*flags, *switches, '-fsyntax-only', source], capture_output=True, text=True)
        if diagnostic is None:
            p.check_returncode()
        elif p.returncode != 1 or not any(NAME in s and diagnostic in s for s in p.stderr.splitlines()):
            raise SystemExit(f'wrong refusal for {source} {switches}: {p.stderr}')
    print('3 expected compile refusals, 1 caller definition accepted')

    def build():
        subprocess.run([*flags, ON, check, '-o', exe], check=True)

    build()
    subprocess.run([exe], check=True)
    text = (CORE / 'cuda_builtins.h').read_text()
    old = 'return emu::bits<double>(v);'
    if text.count(old) != 1:
        raise SystemExit('ambiguous fault injection')
    (tmp / 'cuda_builtins.h').write_text(text.replace(old, 'return static_cast<double>(v);'))
    build()
    p = subprocess.run([exe], capture_output=True, text=True)
    if (p.returncode, p.stderr) != (1, '8000000000000000 became c3e0000000000000\n'):
        raise SystemExit(f'unexpected numeric-cast result: {p.returncode} {p.stderr}')
    print('numeric-cast fault detected at negative zero')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as work:
        verify(Path(work))
