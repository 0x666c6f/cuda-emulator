from pathlib import Path
import math, struct, sys
def decode(m):
    exp, frac = divmod(m,8)
    return (8+frac)*2.**(exp-10) if exp else frac/512.
def narrow(v):
    if math.isnan(v): return 127
    sign=128 if math.copysign(1,v)<0 else 0
    return sign+min(range(127),key=lambda q:(abs(min(abs(v),448.)-decode(q)),q&1))
def single(i):
    return struct.unpack('>f',bytes.fromhex(i))[0]
dense=[single(x) for x in '3f880001 bf97ffff 40000000 bf000000 3f800000 c0000000 3f000000 3fc00000'.split()]
def quant(i,k,a,case):
    if case in (2,3):
        s=(-1)**i
        if (a and i==5 and k==11) or (not a and i==6 and k==22): v=math.nan
        elif k>1: v=s*0.
        elif not a: v=s
        else: v=s*math.inf if k==0 else 2.**-9
    else:
        if case==5: k^=1
        v=dense[(i+(k+k//8+i//8 if a else 3*k+1+k//4))%8]
        if case==4: v=struct.unpack('>e',struct.pack('>e',v))[0]
    return narrow(v)
def val(q):
    return math.nan if q%128==127 else (-1)**(q//128)*decode(q%128)
def row(case):
    a=[[quant(i,k,True,case) for k in range(32)] for i in range(16)]
    b=[[quant(i,k,False,case) for k in range(32)] for i in range(8)]
    def bits(i,j):
        d=8*i+j+1+sum(val(x)*val(y) for x,y in zip(a[i],b[j]))*2.**(i%3+j%3-2)
        return 0x7fffffff if math.isnan(d) else int.from_bytes(struct.pack('>f',d),'big')
    rows=[]
    for g in range(8):
        for t in range(4):
            rows.append([int.from_bytes(bytes(z[k:k+4]),'little') for k in (t*4,t*4+16) for z in (a[g],a[g+8])]+
                        [int.from_bytes(bytes(b[g][k:k+4]),'little') for k in (t*4,t*4+16)]+
                        [bits(i,j) for i in (g,g+8) for j in (2*t,2*t+1)])
    return rows
tiles=[row(i) for i in range(6)]
def delta(tiles):
    for case in (4,5):
        for tag,start,end in [('A',0,4),('B',4,6),('D',6,10)]:
            ds=[(l,r-start,hex(tiles[0][l][r]),hex(tiles[case][l][r])) for l in range(32) for r in range(start,end) if tiles[0][l][r]!=tiles[case][l][r]]
            nb=sum(sum(x!=y for x,y in zip(a.to_bytes(4,'little'),b.to_bytes(4,'little'))) for p,q in zip(tiles[0],tiles[case]) for a,b in zip(p[start:end],q[start:end]))
            print(case,tag,'words',len(ds),'bytes',nb,'first',ds[:1])
if sys.argv[1]=='mutants':
    delta(tiles)
    for name,i,l,r,flip in [('A_sign',2,22,0,1<<31), ('B_class',2,25,5,1<<16),('D_payload',2,3,6,1),('D_class',2,3,6,0x7fffff),('finite',0,0,6,1),('shared_K',0,0,0,0)]:
        copy=[[lane[:] for lane in tile] for tile in tiles]
        copy[i][l][r]^=flip
        if name=='shared_K': copy[0]=copy[5]
        Path(name+'.bad').write_text(''.join(' '.join('%08x'%x for x in lane)+'\n' for tile in copy for lane in tile))
else:
    lines=Path(sys.argv[1]).read_text().splitlines()
    assert len(lines)==192 and all(len(x)==89 for x in lines)
    real=[[list(map(lambda x:int(x,16),line.split())) for line in lines[i*32:(i+1)*32]] for i in range(6)]
    delta(real)
    for i,rs in enumerate(real):
        for tag,start,end in [('A',0,4),('B',4,6),('D',6,10)]:
            ds=[(l,r-start,hex(tiles[i][l][r]),hex(rs[l][r])) for l in range(32) for r in range(start,end) if tiles[i][l][r]!=rs[l][r]]
            print(i,tag,'errors',len(ds),'first',ds[:1])
    assert real==tiles
