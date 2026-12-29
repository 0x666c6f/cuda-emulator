# SPDX-License-Identifier: Apache-2.0
"""Replay the captured GB10 conversions and run independent CPU references."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent


def replay(part, inputs, outputs):
    golden = json.loads((root / 'gb10.json').read_text())[part]
    source = inputs.read_bytes()
    if (hashlib.sha256(source).hexdigest() if source else None) != golden['input_sha256']:
        raise ValueError(f'{part}: inputs differ from GB10 capture')
    if outputs.stat().st_size != golden['output_bytes']:
        raise ValueError(f'{part}: wrong GB10 output length')

    def matches(data):
        return hashlib.sha256(data).hexdigest() == golden['output_sha256']

    data = outputs.read_bytes()
    if not matches(data):
        raise ValueError(f'{part}: output differs from GB10, got {hashlib.sha256(data).hexdigest()}')
    if part == 'specials':
        # Flip one scalar result just past the first run index.
        bad = bytearray(data)
        bad[4] ^= 1
        if matches(bad):
            raise ValueError('GB10 comparison accepted a one-bit fault')
    print(part, 'GB10 match', golden['output_sha256'])


part, binary = sys.argv[1:]
py = [sys.executable, '-IB']
with tempfile.TemporaryDirectory() as work:
    inputs = Path(work) / 'in.bin'
    outputs = Path(work) / 'out.bin'
    if part == 'pairs':
        generate = [root / 'samples.py']
        compare = root / 'reference.py'
        (Path(work) / 'order').write_bytes((root / 'order').read_bytes())
    elif part in ('finite', 'narrow'):
        compare = root / (part + '.py')
        generate = [compare, '--generate']
    elif part == 'expand':
        compare = root / 'expand.py'
        generate = None
    elif part == 'specials':
        compare = generate = None
    else:
        raise ValueError(part)
    with inputs.open('wb') as stream:
        if generate:
            subprocess.run(py + generate, stdout=stream, check=True)
    with inputs.open('rb') as src, outputs.open('wb') as dst:
        subprocess.run([binary], stdin=src, stdout=dst, check=True)
    if part != 'pairs':
        replay(part, inputs, outputs)
    if compare:
        subprocess.run(py + [compare, outputs], cwd=work, check=True)
