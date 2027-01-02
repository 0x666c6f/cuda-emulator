# SPDX-License-Identifier: Apache-2.0
"""FP32 products in units of 2^-298. Full integer division with explicit remainder."""
from pathlib import Path
import struct,hashlib,sys
S=1<<31
I=0x7f800000
Q=0x7fffffff
def integer(x):
    e,f=divmod(x&~S,1<<23)
    n=((1<<23)|f)<<(e-1) if e else f
    return -n if x&S else n
def convert(x,mode,negative_zero=False):
    sign=S if x<0 or (not x and negative_zero) else 0
    n=abs(x)
    drop=max(149,n.bit_length()-24)
    q,r=divmod(n,1<<drop)
    up=(mode=='rd' if sign else mode=='ru')
    if mode=='rn':
        mid=1<<(drop-1)
        if r>mid or (r==mid and q&1): q+=1
    elif up and r: q+=1
    w=q+((drop-149)<<23)
    if w>=I: w=I if up or mode=='rn' else I-1
    return sign|w
def add(x,y,z,op,mode):
    a,b,c=x&~S,y&~S,z&~S
    if a>I or b>I or (op=='fma' and c>I): return Q
    if op=='add':
        v=(integer(x)+integer(y))<<149
        if a==I and b==I and (x^y)&S: return Q
        if a==I or b==I: return x if a==I else y
        return convert(v,mode, bool(x&S) if not ((x^y)&S) else mode=='rd')
    ps=(x^y)&S
    if (a==I and b==0) or (b==I and a==0): return Q
    if a==I or b==I:
        if op=='fma' and c==I and (z&S)!=ps: return Q
        return I|ps
    prod=integer(x)*integer(y)
    if op=='mul': return convert(prod,mode,ps)
    if c==I: return z
    return convert(prod+(integer(z)<<149),mode,ps if (z&S)==ps else mode=='rd')
def check_device(data, names):
    # GB10 capture.cu, little endian x then y, in input order for each call.
    lines = Path(__file__).with_name('golden.txt').read_text().splitlines()
    if len(data) != 65536 * 96 or len(lines) != 12 or len(names) != 12:
        raise ValueError('incomplete FP32 pair replay')
    for i, name in enumerate(names):
        column = b''.join(data[t:t+8] for t in range(8*i, len(data), 96))
        if lines[i].split() != [name, hashlib.sha256(column).hexdigest()]:
            raise ValueError(f'{name} differs from GB10')

def run():
    names=Path("order").read_text().splitlines()
    modes=['rn','rz','rd','ru']
    assert names==['__f'+op+'2_'+m for op in ('fma','add','mul') for m in modes]
    raw=Path('in.bin').read_bytes()
    assert len(raw)==65536*24
    gold=[bytearray() for _ in names]
    split=[0]*4
    for frame in struct.iter_unpack('<6I',raw):
        for lane in (0,1):
            x,y,z=frame[lane::2]
            for i,op in enumerate(('fma','add','mul')):
                for j,mode in enumerate(modes):
                    value=add(x,y,z,op,mode)
                    gold[4*i+j]+=struct.pack('<I',value)
                    if i==0: split[j]+=value!=add(add(x,y,0,'mul',mode),z,0,'add',mode)
    print("different if split multiply/add",split)
    assert min(split)>0
    for path in sys.argv[1:]:
        data=Path(path).read_bytes()
        check_device(data, names)
        bad=0
        for i,name in enumerate(names):
            expect=gold[i]
            actual=b''.join(data[t:t+8] for t in range(8*i,len(data),96))
            def words(buf): return struct.unpack('<131072I',buf)
            wrong=[(n,hex(x),hex(y)) for n,(x,y) in enumerate(zip(words(expect),words(actual))) if x!=y]
            swapped=sum(x!=y for x,y in struct.iter_unpack('<II',actual))*2
            mismatch=sum(x!=y for x,y in zip(words(expect),words(gold[4*(i//4)+(i+1)%4])))
            assert swapped and mismatch
            print(name,len(wrong),'/131072',wrong[:1],'swap',swapped,'rounding',mismatch,hashlib.sha256(actual).hexdigest())
            bad+=len(wrong)
        if bad: raise SystemExit(f'{bad} wrong words')
if __name__=='__main__': run()
