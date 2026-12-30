"""Independent exact expectations for sparse width-512 normalization rows.

No host floating-point operations. Optional check of every translated trace field.
"""
from fractions import Fraction as F
from functools import lru_cache


@lru_cache(None)
def decode(word, p=23):
    sign = -1 if word >> (p+8) else 1
    e, m = (word >> p) & 255, word & ((1<<p)-1)
    if e == 255:
        raise ValueError('nonfinite')
    return sign*((1<<p)+m if e else m) * F(2)**(max(e,1)-127-p)

@lru_cache(None)
def rn(x, p=23, root=False):
    """Round x or sqrt(x) to binary32 (p=23) or bfloat16 (p=7)."""
    if x < 0:
        if root: raise ValueError('negative square root')
        return rn(-x,p) | (1<<(p+8))
    def threshold(v):
        return v*v if root else v
    lo, hi = 0, (255<<p)-1
    if x >= threshold(decode(hi,p)): raise ValueError('outside fixture range')
    while lo+1<hi:
        test = (lo+hi)//2
        if threshold(decode(test,p)) <= x:
            lo=test
        else:
            hi=test
    mid = threshold((decode(lo,p)+decode(hi,p))/2)
    return hi if x>mid or (x==mid and lo%2) else lo
