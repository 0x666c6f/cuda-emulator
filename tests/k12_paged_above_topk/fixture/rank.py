# SPDX-License-Identifier: Apache-2.0
"""Independent sorted-score oracle for the four-row SHORT group starting at 300."""
from struct import pack, unpack, pack_into
from scalar import bf,wide,f,e4

MASK = (1<<64)-1
def mix(i):
    z = (i + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def selection(buf, tables, low=False):
    q = [bf(f(f((mix(i+3)%2001)/1000)*2)-2) for i in range(300*32,304*32)]
    heads = unpack('<8f',buf[3200:3232])
    keys = [buf[i:i+20] for i in range(3232,9312,20)]
    guard = b'\xa5'*128
    scores = bytearray(b'\xa5'*(24*1536*4))
    ids, details = [], []
    for r in range(4):
        values = []
        for pos,key in enumerate(keys[:301+r]):
            scale, = unpack('<f',key[16:])
            score = 0.
            for h in range(2):
                start = r*32+h*16
                acc = 0.
                for code,x in zip(key[:16],q[start:start+16]):
                    acc = f(acc+wide(x)*e4(code)*scale)
                score = f(score+f(heads[2*r+h]*max(0.,acc)))
            values.append(score)
        pack_into('<%df'%len(values),scores,r*1536*4,*values)
        ranked = sorted(range(len(values)),key=lambda i:(values[i],-i if low else i),reverse=True)
        chosen = sorted(ranked[:300])
        ids.extend(chosen)
        threshold = values[ranked[299]]
        details.append(dict(row=300+r,excluded=sorted(ranked[300:]),ties=[i for i,v in enumerate(values) if v==threshold],
                            threshold=threshold,tail=chosen[-4:]))
    inputs = bytearray()
    for pages in tables.values():
        inputs += pack('<128H',*q)+buf[3200:3232]+pack('<6I',*(pages or range(6)))+b'\xff'*104
        arena = bytearray(b'\xa5'*(9*256*20))
        for i,k in enumerate(keys):
            rec = pages[i//256]*256 + i%256 if pages else i
            arena[rec*20:rec*20+20] = k
        inputs.extend(arena)
    result = guard+scores+guard+guard+pack('<1200i',*ids)+guard
    return bytes(inputs),result*3,details
