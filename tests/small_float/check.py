# SPDX-License-Identifier: Apache-2.0
"""Exercise CPU binaries with the same input streams as the public CUDA calls."""
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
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
    else:
        raise ValueError(part)
    with inputs.open('wb') as stream:
        if generate:
            subprocess.run(py + generate, stdout=stream, check=True)
    with inputs.open('rb') as src, outputs.open('wb') as dst:
        subprocess.run([binary], stdin=src, stdout=dst, check=True)
    subprocess.run(py + [compare, outputs], cwd=work, check=True)
