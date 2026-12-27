# SPDX-License-Identifier: Apache-2.0
"""Freeze experts.rs Fp4, offset 64, salt 1 before calling the adapter."""
from build import P, cuda, guard, h, json, need, run, sys
from struct import pack, unpack
from hashlib import sha256
from math import isfinite

def f(x):
    return unpack('<f', pack('<f', x))[0]

def mix(i):
    mask = 2**64 - 1
    x = (i + 0x9e3779b97f4a7c15) & mask
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9 & mask
    x = (x ^ (x >> 27)) * 0x94d049bb133111eb & mask
    return x ^ (x >> 31)

def bf(x):
    v = unpack('<I', pack('<f', x))[0]
    return pack('<H', (v + 32767 + ((v >> 16) & 1)) >> 16)

guard()
b = P('build')
need(sys.byteorder == 'little' and not (b/'freeze.json').exists())
src = cuda/'kernels/k06_experts.cu'
need(h(src) == 'e2ccc70b6a6b965ce194929aeb2c7be148e8a5dd213c714c2dd3d16c6d5e2d58')
need(h(cuda/'tests/experts.rs') == '505808e75e090ad48e260322de4f16f77e5dddc85e17fb39e375be0964a9690f')
routes = [(3,0,.21),(0,1,.17),(11,2,.13),(7,4,.12),(5,5,.11),(3,8,.09),(9,9,.07)]
norm = b''.join(bf(f(.8)+f(f(.05)*(i%7))) for i in range(768))
x = pack('<768e', *(f(f((mix(1000003+i)%4001)/1000.)-2.) for i in range(768)))
flat = norm+x+pack('<I',7)+b''.join(pack('<IIf', *r) for r in routes)
# GroupsLayout for 12 experts, 1 token, 10 slots. Explicit separate
# arrays make the repeated expert and unused tail independently visible.
def array(fmt, count, values):
    return pack('<'+str(count)+fmt, *values, *([0]*(count-len(values))))
groups = (pack('<I',6) + array('I',13,[3,0,11,7,5,9]) + array('I',13,[2,1,1,1,1,1])
          + bytes(394*4) + array('I',394,[0,8,1,2,4,5,9])
          + array('f',394,[.21,.09,.17,.13,.12,.11,.07]))
(b/'tail.bin').write_bytes(norm+pack('<I',1)+x+groups)
run('cc-reference',['g++','-std=c++17','-O2','-fno-fast-math','-ffp-contract=off',
                    'fixture/reference.cpp','-o','build/reference'],45)
raw = run('scalar',['build/reference'],30,flat)
weights = sha256(raw[:40108032]).hexdigest()
need(weights == '2061d699dbc342dc909a29612abc4fa75a0feed465d0bb312d606570a564faf2')
lengths = dict(h=81920, y=30720, out=1536, queue=768)
size = sum(lengths.values())
need(len(raw) == 40108032+2*size)
green, red = raw[-2*size:-size], raw[-size:]
(b/'clean.bin').write_bytes(green)
(b/'mutant.bin').write_bytes(red)
fields = {}
off = 0
for name, n in lengths.items():
    good, bad = green[off:off+n], red[off:off+n]
    diff = [i for i in range(n) if good[i] != bad[i]]
    fields[name] = dict(start=off, bytes=n, clean=sha256(good).hexdigest(),
                        mutant=sha256(bad).hexdigest(), differences=len(diff),
                        first_local=[diff[0],good[diff[0]],bad[diff[0]]] if diff else None)
    if name == 'y':
        need(diff and min(diff)//3072 == max(diff)//3072 == 8)
    elif name == 'out':
        vals = [unpack('<f',b'\0\0'+good[i:i+2])[0] for i in range(0,n,2)]
        need(diff and all(map(isfinite,vals)) and max(map(abs,vals)) > .1)
    else:
        need(not diff)
    off += n
line = b'red[idx] * g_weight[ent0 + m] * 4.0f;'
need(src.read_bytes().count(line) == 1)
(b/'k06_experts.cu').write_bytes(src.read_bytes().replace(line,line.replace(b'ent0 + m',b'ent0')))
paths = [*P('fixture').glob('*'),src,b/'tail.bin',b/'clean.bin',b/'mutant.bin',b/'k06_experts.cu',
         b/'scalar.stdout',b/'scalar.stdin']
seal = dict(weights=weights,fields=fields,sha256={str(x):h(x) for x in paths})
(b/'freeze.json').write_text(json.dumps(seal,indent=2)+'\n')
print(h(b/'freeze.json'),fields)
