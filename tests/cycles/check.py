# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib
import lzma
import subprocess
import sys

here = Path(__file__).resolve().parent
steps = lzma.decompress((here / 'cycles.xz').read_bytes())
if hashlib.sha256(steps).hexdigest() != '309a358cd248430f2f470584cd170e1837f5b687fd36306917807f64134495b5':
    raise ValueError('cycle table')
data = steps + lzma.decompress((here.parent / 'approx_ftz' / 'gb10.xz').read_bytes())
cmd = [sys.argv[1], here / 'gb10.txt']
bad = subprocess.run(cmd + ['stale'], input=data, stderr=subprocess.PIPE)
if not bad.returncode or b'GB10 math tables not loaded' not in bad.stderr:
    raise ValueError('failed reload retained a usable table')
out = subprocess.check_output(cmd + ['divide'], input=data)
edge = lzma.decompress((here / 'edges.xz').read_bytes())
if len(edge) != 4096 * 24 or len(out) != 262144 * 24:
    raise ValueError('wrong division capture length')
for offset in range(0, len(edge), 8):
    if out[offset:offset+8] != edge[offset:offset+8]:
        raise ValueError(f'division differs at row {offset // 24}, result {offset // 8 % 3}')
if hashlib.sha256(out).hexdigest() != '87f07c22a6a32619bf133689f9e4831379cbb59b6e017f863aac68a7f0c0a8e0':
    raise ValueError('division differs from GB10')
print('786432 division words matched GB10 digest')
subprocess.run(cmd, input=data, check=True)
