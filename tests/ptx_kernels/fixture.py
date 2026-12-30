# SPDX-License-Identifier: Apache-2.0
"""Collect only the original device definitions and the unmodified grid planner."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROGRAMS = {
    'gdp': [('k10_prefill.cu', 40, 116), ('k10_prefill.cu', 506, 748)],
    'batch': [('k03_batch.cu', 26, 259), ('k03_batch.cu', 428, 472)],
    'columns': [('k08_columns.cu', 38, 404), ('k08_columns.cu', 423, 662)],
}

# Several files define helpers with the same name. Preserve each namespace
# separately, in a fixed order so that the digest also checks composition.
HELPERS = {
    'k03_batch': [(50, 55)],
    'k03_linear': [(166, 172), (353, 359), (611, 623), (672, 678), (686, 690)],
    'k06_experts': [(297, 309)],
    'k07_ring': [(93, 95)],
    'k08_columns': [(69, 77)],
    'k08_prefill': [(63, 96)],
    'k11_dsa': [(440, 444), (1365, 1373), (2164, 2179), (2245, 2248)],
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def extract(crate, work):
    fixture = json.loads((HERE / 'gb10.json').read_text())
    for name, digest in fixture['files'].items():
        if sha((crate / name).read_bytes()) != digest:
            sys.exit(f"unexpected {name}, use the fixture at {fixture['revision']}")

    def store(name, text):
        path = work / (name + '.inc')
        if sha(text) != fixture['sha256'][path.name]:
            sys.exit(f'{name} does not match the capture')
        path.write_bytes(text)

    for name, pieces in PROGRAMS.items():
        text = b'namespace {\n'
        for file, start, end in pieces:
            source = (crate / 'kernels' / file).read_bytes().splitlines(keepends=True)
            text += b''.join(source[start-1:end])
        text += b'}\n'
        store(name, text)

    text = b''
    for stem, pieces in HELPERS.items():
        source = (crate / 'kernels' / (stem + '.cu')).read_bytes().splitlines(keepends=True)
        text += ('namespace ' + stem + ' {\n').encode()
        for start, end in pieces:
            text += b''.join(source[start-1:end])
        text += b'}\n'
    store('sites', text)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: fixture.py CRATE DIRECTORY')
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
