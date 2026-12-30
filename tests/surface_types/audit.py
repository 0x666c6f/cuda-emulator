"""Cross-check matrix.csv independently against the installed CUDA 13.5 prototype text."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

here = Path(__file__).resolve().parent
cuda = Path(sys.argv[1]) if len(sys.argv)>1 else Path('/usr/local/cuda-13.5')
header = (cuda / 'include/surface_indirect_functions.h').read_bytes()
info = json.loads((here / 'results.json').read_text())
if hashlib.sha256(header).hexdigest()!=info['cuda_header_sha256']:
    raise SystemExit('CUDA header changed since compilation')
source = header.decode()
payloads = re.findall(r'__nv_isurf_trait<([^>]+)> \{ typedef void type;', source)
expected = set()
for declaration in re.findall(r'^static __device__ +(.+)\s*$', source, re.M):
    ret, fn, args = re.fullmatch(r'(.+?)\s+(surf\w+)\((.+)\)', declaration.strip()).groups()
    if not args.endswith(' = cudaBoundaryModeTrap'):
        raise SystemExit(f'Unexpected boundary default for {fn}')
    types = [re.sub(r'\s*\w+$', '', x).strip().replace(' *','*') for x in args.split(' =')[0].split(', ')]
    if '__nv_isurf_trait' in ret:
        ret = 'void'
    form = 'write' if fn.endswith('write') else 'read_pointer' if types[0]=='T*' else 'read_value'
    for t in payloads:
        pointer = re.sub(r'\bT\b', t, ret+' (*)('+', '.join(types)+')')
        expected.add((t,fn,form,pointer))
with (here/'matrix.csv').open() as f:
    rows = list(csv.DictReader(f))
if len(rows)!=735 or len(expected)!=735:
    raise SystemExit('Incomplete CUDA matrix')
for side in ('cuda','emulator'):
    actual = {(r['payload'],r['function'],r['form'],r[side+'_exact_type']) for r in rows if r[side+'_call']=='accepted'}
    if expected!=actual:
        raise SystemExit(f'{side} disagrees with declarations {expected ^ actual}')
    with (here/'unsupported.csv').open() as f:
        negative = list(csv.DictReader(f))
    wanted = {(t,fn,form) for _,fn,form,_ in expected for t in ['bool','double','int3','UserPixel']}
    if len(negative)!=84 or wanted!={(r['payload'],r['function'],r['form']) for r in negative if r[side+'_call']=='rejected'}:
        raise SystemExit(f'{side} incorrect negative coverage')
for row in rows:
    status = 'mismatch' if row['function']=='surfCubemapLayeredwrite' else 'match'
    if row['mutant_call']!='accepted' or row['mutant_exact_type']!=status:
        raise SystemExit('Incorrect mutation evidence '+row['probe'])
print('Verified all 735 function types against the CUDA header, 84 negative cases and the mutation grid.')
