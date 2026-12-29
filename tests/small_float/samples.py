# SPDX-License-Identifier: Apache-2.0
"""65536 asymmetric triples of FP32 pairs, including special values in every argument."""
import struct,sys,itertools
def samples():
    edge = [0,1,2,0x7fffff,0x800000,0x800001,0x33800000,0x3f000000,0x3f7fffff,0x3f800000,
            0x3f800001,0x40000000,0x7f7fffff,0x7f800000,0x7f800001,0x7fc00123]
    values = edge + [x | 0x80000000 for x in edge]
    rows=list(itertools.product(values,repeat=3))
    # (1+2^-23)(1-2^-23) - 1 distinguishes one rounding from two.
    rows.append((0x3f800001, 0x3f7ffffe, 0xbf800000))
    seed=0x932c8d19
    def draw():
        nonlocal seed
        seed=(1664525*seed+1013904223)&0xffffffff
        return seed
    while len(rows)<65536:
        rows.append((draw(),draw(),draw()))
    for i,(a,b,c) in enumerate(rows):
        x,y,z=rows[(i*31337+27183)&65535]
        yield a,x,b,y,c,z
if __name__=="__main__":
    sys.stdout.buffer.write(b"".join(struct.pack("<6I",*s) for s in samples()))
