# SPDX-License-Identifier: Apache-2.0
"""Only materialize saved bytes. Never invoke a producer."""
from pathlib import Path
from hashlib import sha256
import sys
a,w = map(Path,sys.argv[1:])
def load(path,h):
    data=path.read_bytes()
    if sha256(data).hexdigest()!=h:
        raise SystemExit('pin '+str(path))
    return data

load(a/'receipt.json','6cc0d16b3806549360d80e966341f98fee3262a3280f5f4668b3702af8c7eebc')
wire=load(a/'read-3kd31xkb/select-ascending.actual','4f5b0d680f3c7a49b60db7b46341ba000010a949a5c090b2cc3f18fa53e8301e')
saved=load(a/'above.bin','51ebe3d818e20c8fc62d994bb1683d4cc37d2c41a950ae351f52be4dbcab6a51')
raw=load(w/'input.bin','806962c8d59242e2ae271b128e9d746912e01cc6ae35cd22e69743ab3ec680cd')
q=raw[-333*1728:][:333*1600]
if q[300*1600:302*1600]!=saved[:3200]:
    raise SystemExit('qkv offset')
group=24*1536*4+4800+512
if len(wire)!=3*group:
    raise SystemExit('selector layout')
with Path('fixture/material.bin').open('xb') as f:
    f.write(q[302*1600:304*1600]+saved[3232:])
    for layout in range(3):
        at=layout*group
        for r in (2,3):
            off=at+128+1536*4*r
            f.write(wire[off:off+4*(301+r)])
        end=at+group-128
        f.write(wire[end-2400:end])
