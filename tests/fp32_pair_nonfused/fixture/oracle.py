# SPDX-License-Identifier: Apache-2.0
"""FP32 products in units of 2^-298. Full integer division with explicit remainder."""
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
def evaluate(x,y,op,mode):
    a,b=x&~S,y&~S
    if a>I or b>I: return Q
    if op=='add':
        v=(integer(x)+integer(y))<<149
        if a==I and b==I and (x^y)&S: return Q
        if a==I or b==I: return x if a==I else y
        return convert(v,mode, bool(x&S) if not ((x^y)&S) else mode=='rd')
    ps=(x^y)&S
    if (a==I and b==0) or (b==I and a==0): return Q
    if a==I or b==I: return I|ps
    return convert(integer(x)*integer(y),mode,ps)
