# SPDX-License-Identifier: Apache-2.0
"""accept.py CORPUS OUT: for each expression, whether ptxas 13.5 takes `mov.b64 %rd1, E;` for an sm_121a, and its error."""
import subprocess, sys, tempfile, os
from concurrent.futures import ThreadPoolExecutor
PTXAS = '/usr/local/cuda-13.5/bin/ptxas'
def one(e):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'p.ptx')
        open(p, 'w').write(f'.version 9.0\n.target sm_121a\n.address_size 64\n.visible .entry k(.param .u64 p) {{\n.reg .b64 rd<3>;\nld.param.u64 rd2, [p];\nmov.b64 rd1, {e};\nst.global.u64 [rd2], rd1;\n}}\n')
        r = subprocess.run([PTXAS, '-arch=sm_121a', p, '-o', os.path.join(d, 'p.cubin')], capture_output=True, text=True)
        msg = ' '.join(r.stderr.split())[:160].replace(p, 'p.ptx')
        return e, r.returncode == 0, msg
es = open(sys.argv[1]).read().split('\n')
es = [e for e in es if e]
with ThreadPoolExecutor(16) as x:
    res = list(x.map(one, es))
with open(sys.argv[2], 'w') as f:
    for e, ok, msg in res: f.write(f"{'+' if ok else '-'} {e}{'' if ok else '  # ' + msg}\n")
print(sum(ok for _, ok, _ in res), 'of', len(res), 'taken')
