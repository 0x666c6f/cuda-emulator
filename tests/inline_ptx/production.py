# SPDX-License-Identifier: Apache-2.0
"""Materialize byte-for-byte production kernel definitions for both compilers."""
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(crate, output):
    fixture = json.loads((HERE / 'gb10.json').read_text())['production']
    for name, digest in fixture['files'].items():
        if sha(crate / name) != digest:
            sys.exit(f"unexpected {name}, use the fixture at {fixture['revision']}")

    def lines(name, first, last):
        return b''.join((crate / 'kernels' / name).read_bytes().splitlines(keepends=True)[first-1:last])

    # Four global kernels and their device helpers. Leave out unrelated
    # kernels and host launchers. Only the anonymous namespace needs closing.
    contents = (b'namespace {\n' + lines('k03_linear.cu', 611, 668) + b'}\n' +
                lines('k04_fp8.cu', 29, 86) + b'}\n' + lines('k05_router.cu', 29, 205) + b'}\n')
    if hashlib.sha256(contents).hexdigest() != fixture['kernels.inc']:
        sys.exit('the selected kernel text differs from the GB10 capture')
    output.write_bytes(contents)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: production.py CRATE DIRECTORY')
    extract(Path(sys.argv[1]), Path(sys.argv[2]) / 'kernels.inc')
