# SPDX-License-Identifier: Apache-2.0
"""What the runtime says about the device and a kernel, against a GB10. README.md says what each line holds.

check.py replay|faults CXX LIBRARY
check.py digests FILE    the text of gb10.txt from a program's output"""
import hashlib
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HEADER = 'emu/device_names.h'


def digests(text):
    """The three large tables as a number of lines and a digest each, all other lines as they are."""
    tables, rest = {}, []
    for line in text.splitlines():
        table = re.match(r'(49152|1000) (active|potential|available)\b', line)
        tables.setdefault(table[0], []).append(line) if table else rest.append(line)
    return [f'{name}: {len(lines)} lines, {hashlib.sha256(chr(10).join(lines).encode()).hexdigest()[:16]}' for name, lines in tables.items()] + rest


def answers(work, change=None):
    cxx, library = sys.argv[2:]
    work.mkdir()
    front = []
    if change:
        old, new = change
        text = (ROOT / HEADER).read_text()
        assert text.count(old) == 1, (old, text.count(old))
        (work / 'device_names.h').write_text(text.replace(old, new))
        front = [f'-I{work}']
    subprocess.run([cxx, '-std=c++17', '-w', '-pthread', *front, f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}', '-include', 'nvcc.h', '-include', 'device_names.h',
                    '-x', 'c++', HERE / 'program.cu', '-x', 'none', library, '-o', work / 'program'], check=True, timeout=300)
    return digests(subprocess.run([work / 'program'], check=True, stdout=subprocess.PIPE, text=True, timeout=300).stdout)


FAULTS = {  # changes of the header, and lines that must differ
    'every kernel has the same limit': (('most.try_emplace(kernel, 49152)', 'most.try_emplace(nullptr, 49152)'), {'set 60000', 'set 1000'}),
    'one kilobyte less for a block': (('(bytes + 1024)', '(bytes + 2048)'), {'49152 active', '49152 potential', '1000 active'}),
    'the smallest of the best sizes': (('blocks * threads > best', 'blocks * threads >= best'), {'49152 potential'}),
    'a warp of 64 lanes': (('(threads + 31) / 32', '(threads + 63) / 64'), {'49152 active', '49152 available'}),
    'an error that stays': (('  emu::rt::take_last_error();', '  '), {'then set'}),
}


def main(work):
    want = (HERE / 'gb10.txt').read_text().splitlines()
    if sys.argv[1] == 'replay':
        got = answers(work / 'replay')
        assert got == want, [x for x in zip(want, got) if x[0] != x[1]]
        return print(f'{len(want)} lines of a GB10')

    def one(item):
        i, (what, (change, cases)) = item
        got = answers(work / str(i), change)
        differ = {line.split(':')[0] for line in want if line not in got}
        assert cases <= differ and len(differ) < len(want), (what, differ)
        return f'{what}: {len(differ)} of {len(want)} lines differ'
    with ThreadPoolExecutor(3) as pool:
        print(*pool.map(one, enumerate(FAULTS.items())), sep='\n')


if __name__ == '__main__':
    if sys.argv[1] == 'digests':
        print(*digests(Path(sys.argv[2]).read_text()), sep='\n')
    else:
        with tempfile.TemporaryDirectory(prefix='device-names-') as folder:
            main(Path(folder))
