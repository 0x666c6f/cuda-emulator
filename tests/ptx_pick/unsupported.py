# SPDX-License-Identifier: Apache-2.0
"""Optional toolkit check for PTX families that cannot be assembled for this target."""
from pathlib import Path
import subprocess
import tempfile


def names():
    for ty in ('u16x2', 's16x2', 'u8x4', 's8x4'):
        for cmp in 'eq ne lt le gt ge lo ls hi hs'.split():
            if ty.startswith('s') and cmp in ('lo', 'ls', 'hi', 'hs'):
                continue
            yield f'set.{cmp}.{ty}'


def assemble(work, target, op):
    filename = work / 'unit.ptx'
    filename.write_text(f'.version 9.5\n.target {target}\n.address_size 64\n'
                        '.visible .entry test() {\n.reg .b32 r<3>;\n'
                        f'{op} r0,r1,r2;\nret;\n}}\n')
    return subprocess.run(['ptxas', '-arch=' + target, filename, '-o', work / 'test.cubin'],
                          text=True, capture_output=True, timeout=15)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as d:
        for i, op in enumerate(names(), 1):
            good = assemble(Path(d), 'sm_107f', op)
            bad = assemble(Path(d), 'sm_121a', op)
            if good.returncode or not bad.returncode or 'not supported' not in bad.stderr:
                raise SystemExit((op, good.stderr, bad.stderr))
            print(op, 'assembled for sm_107f and unavailable on sm_121a')
    print(i, 'unsupported forms retained')
