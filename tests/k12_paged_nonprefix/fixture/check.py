# SPDX-License-Identifier: Apache-2.0
"""Run from the directory with fixture/, repo/ and consumer/. Only local native CPU builds."""
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess as sp
import sys
import tempfile
from scalar import oracle, ROOM
from struct import pack
from functools import lru_cache

PIN = {'repo': '3f33da9ececbcc37fb1ab4be999366eb57bbfde4 84420cce3249e613a20a6237d5b0d02aaa97a4f0',
       'consumer': 'daa208b9142bcdd594e85aae89a371ba24d63e94 f688c6de6ebe4e64ac78c69d02832eeffecf7f20'}
CUDA = Path('consumer/crates/sparkplug-cuda')
K11 = CUDA/'kernels/k11_dsa.cu'
ID = 'paged::a_slot_through_a_table_stores_selects_and_attends_as_without_one'
LAUNCH = Path('repo/tests/k12_smqa/launch.cpp')
from math import isfinite
from struct import unpack, unpack_from

MUTATIONS = {
    'reuse_sel': ('const int32_t* sel = p.sel + (uint64_t)r * p.topk;',
                  'const int32_t* sel = p.sel;'),
    'reuse_parts': ('const float* rec = p.parts + (uint64_t)blockIdx.x * smqa_row_floats(H, hd, nb);',
                    'const float* rec = p.parts;'),
}
def need(ok, message):
    if not ok:
        raise SystemExit(message)


def digest(data):
    return sha256(data).hexdigest()


def run(argv, timeout, data=b'', order=None):
    env = dict(os.environ)
    if order:
        env['SPARKPLUG_EMU_BLOCK_ORDER'] = order
    p = sp.run(list(map(str,argv)), input=data, capture_output=True, timeout=timeout, env=env)
    print(json.dumps(dict(argv=p.args, timeout_s=timeout, order=order, exit=p.returncode,
                          stdout_sha256=digest(p.stdout), stderr_sha256=digest(p.stderr), bytes=len(p.stdout))), flush=True)
    if p.stderr:
        print(p.stderr.decode(errors='replace'), file=sys.stderr)
    need(p.returncode == 0, 'nonzero process status')
    return p.stdout


def verify():
    for path, identity in PIN.items():
        need(run(['git','-C',path,'log','-1','--format=%H %T'], 5).decode().strip() == identity, path+' pin')
        need(not run(['git','-C',path,'status','--porcelain','--untracked-files=all'], 5), path+' dirty')
    pins = {k:v for v,k in (l.split() for l in Path('repo/adapters/sparkplug/source.sha256').read_text().splitlines())}
    for path in (K11, CUDA/'include/sparkplug_cuda.h', CUDA/'kernels/common.cuh', CUDA/'kernels/spk_l2hint.cuh', CUDA/'shim/rt_internal.h'):
        need(digest(path.read_bytes()) == pins[str(path.relative_to('consumer'))], 'adapter pin '+str(path))
    paged = CUDA/'tests/paged.rs'
    need(digest(paged.read_bytes()) == '93e443104f3d3ead15bb0373ba2301ebcd9c7b68bccd3bf467dc6fb4f80f2de9'
         and paged.read_text().splitlines()[550] == 'fn '+ID.split('::')[1]+'() {', 'selector')
    need(digest(LAUNCH.read_bytes())=='958eaa32fac4c6a05bb8f0c9a9de41c76476c1be5702da20a462d5b60e0735cb','wrapper')


def words(*v):
    return pack('<%dI' % len(v), *v)


def sized(b):
    return words(len(b))+b


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
    verify()
    out = Path(tempfile.mkdtemp(prefix='read-',dir='.')).relative_to(Path.cwd())
    buf = Path('fixture/material.bin').read_bytes()
    need(len(buf)==125908 and digest(buf)=='c3a5be0e002a95f5d3d3754a4ce49ddb15f21e815699726298d68e60df18b76a','material')
    q = buf[:3200]
    keys = [buf[i:i+20] for i in range(3200,9280,20)]
    rows = [buf[i:i+336] for i in range(9280,111424,336)]
    need(all(x & 0x7f80 != 0x7f80 for x in unpack('<1600H',q)), 'nonfinite QKV')
    for record,w in [(v,16) for v in keys]+[(v,320) for v in rows]:
        need(all(c & 127 != 127 for c in record[:w]),'unsupported E4M3 key or value')
        need(all(isfinite(sc) and sc>0 for sc in unpack('<%df'%((len(record)-w)//4),record[w:])), 'scale')
    tables = {'flat':[], 'identity':list(range(6)), 'shuffled':[1,3,2,0,8,5]}
    selection = {}
    picks = {}
    for j,key in enumerate(tables):
        at = 111424+j*4828
        selection[key] = buf[at+2428:at+4828]
        for r in range(2):
            scores = unpack_from('<%df'%(303+r),buf,at+1212*r)
            need(all(map(isfinite,scores)), 'nonfinite scores')
            # Compare the native list to a separate sort of the saved scores.
            excluded = sorted(range(len(scores)),key=lambda i:(scores[i],i))[:3+r]
            indices = tuple(i for i in range(len(scores)) if i not in excluded)
            raw = selection[key][1200*r:1200*(r+1)]
            need(unpack('<300i',raw)==indices==picks.setdefault(r,indices),'selection differs')
            need(sorted(excluded)==([1,4,12] if not r else [5,6,14,18]),'unexpected cutoff')
            print(json.dumps(dict(layout=key,query=302+r,omitted=sorted(excluded),index256=indices.index(256),
                                  selection_sha=digest(raw),scores_sha=digest(buf[at+1212*r:at+1212*r+len(scores)*4]))))

    @lru_cache(None)
    def predict(r,split,sel):
        return oracle(q[1600*r:1600*(r+1)],rows,sel,split)

    refusals = {
        'selection': (1,99,0,0,'K12: empty geometry or null buffer'),
        'entry': (4,99,0,3,'K12: 2 rows are not whole entries of 3'),
        'parts': (4,3,4,0,'K12: qkv and parts must be 8-byte aligned, out 4-byte aligned'),
    }
    def case(layout,split,fault,reject):
        null,skewed,skew,per,msg = refusals[reject] if reject else (4,99,0,0,'')
        room = ROOM*24 if split else 0
        sel = selection[layout] if fault!='prefix_input' else words(*range(300))*2
        head = words(0,2,0,3,160,300,0,room,per,0,133,null,skewed,skew,0,336,1)
        output, parts = bytes([119])*1920, bytes(room*4)
        head += b''.join(map(sized,[q,sel,output,parts]))
        table = tables[layout]
        slot = pack('<Q',1536)+sized(words(*table)+bytes([255])*104 if table else b'')
        slot += pack('<QII',(9 if layout=='shuffled' else 6)*256*336,0,len(rows))
        for pos,row in enumerate(rows):
            rec = 256*table[pos//256]+pos%256 if table else pos
            slot += words(rec)+row
        trace = words(0) if reject else (words(2,0,2,10,2,2,3) if split else words(1,0,2,1))
        if not reject:
            values = []
            partials = []
            for r in range(2):
                correct,ref = predict(r,split,picks[r])
                expected_sel = (tuple(range(300)) if fault=='prefix_input' else
                                picks[0] if fault=='reuse_sel' else picks[r])
                value,part = predict(r,split,expected_sel)
                if fault=='reuse_parts' and split and r:
                    value = values[0]
                red = fault=='prefix_input' or (r==1 and (fault=='reuse_sel' or (fault=='reuse_parts' and split)))
                need((value!=correct)==red,'output sensitivity')
                need((part!=ref)==(red and split and fault!='reuse_parts'),'partial sensitivity')
                changed = []
                if split:
                    for b in range(10):
                        spans = [(8*(10*h+b),8) for h in range(3)]+[(256+1920*b,1920)]
                        if any(ref[a:a+n]!=part[a:a+n] for a,n in spans):
                            changed.append(b)
                first = next(([i,x,y] for i,(x,y) in enumerate(zip(correct,value)) if x!=y),None)
                print(json.dumps(dict(model=fault,layout=layout,row=302+r,split=split,out_sha=digest(value),
                                      parts_sha=digest(part),first=first,changed_blocks=changed)))
                values.append(value)
                partials.append(part)
            output = b''.join(values)
            parts = b''.join(partials).ljust(room*4,b'\0')
        reply = words(4 if reject else 0,1)+sized(msg.encode())+trace+sized(output)+sized(parts)
        return head+slot, reply

    deps = {}
    def compile_one(src, name, extra=()):
        obj = out/(name+'.o')
        dep = out/(name+'.d')
        args = ['g++','-std=c++17','-O1','-w','-fno-fast-math','-ffp-contract=off','-fno-strict-aliasing',
                '-U_FORTIFY_SOURCE','-fno-extern-tls-init','-MMD','-MF',dep,*extra,
                '-Irepo/adapters/sparkplug','-Irepo/emu','-Irepo/emu/include',
                *['-I'+str(CUDA/d) for d in ('kernels','include','shim')],'-c',src,'-o',obj]
        run(args,40)
        for word in dep.read_text().replace(chr(92)+'\n',' ').split()[1:]:
            path = Path(word).resolve().relative_to(Path.cwd())
            deps[str(path)] = digest(path.read_bytes())
        return obj
    core = [compile_one(s, Path(s).stem) for s in ('repo/emu/api.cpp','repo/emu/cuda_emu.cpp','repo/adapters/sparkplug/runtime.cpp')]
    for name in ('baseline', *MUTATIONS):
        extra = []
        if name != 'baseline':
            before, after = MUTATIONS[name]
            source = K11.read_text()
            line = 1487 if name=='reuse_sel' else 1693
            lines = source.splitlines(keepends=True)
            need(lines[line-1].strip()==before, 'source site')
            lines[line-1] = lines[line-1].replace(before,after)
            folder = out/name
            folder.mkdir()
            (folder/K11.name).write_text(''.join(lines))
            extra = ['-I'+str(folder)]
        specs = [(layout,split,name,None) for layout in (tables if not extra else ['shuffled'])
                 for split in (False,True)]
        if not extra:
            specs += [('shuffled',s,'prefix_input',None) for s in (False,True)]
            specs += [('shuffled',True,name,key) for key in refusals]
        data,expected = bytearray(words(len(specs))),bytearray()
        for spec in specs:
            args,reply = case(*spec)
            data.extend(args)
            expected.extend(reply)
        (out/(name+'.input')).write_bytes(data)
        print(json.dumps(dict(name=name,input_sha=digest(data),expected_sha=digest(expected),
                              bytes=len(expected),root=str(out))),flush=True)
        obj = compile_one(LAUNCH,name,extra)
        exe = out/(name+'.exe')
        run(['g++',obj,*core,'-Wl,--no-undefined','-o',exe],15)
        print(json.dumps(dict(executable=str(exe),sha256=digest(exe.read_bytes()))))
        (out/(name+'.expected')).write_bytes(expected)
        for order in (['ascending','descending','seeded:7'] if not extra else ['ascending']):
            got = run([exe],40,data,order)
            (out/(name+'-'+order.replace(':','-')+'.actual')).write_bytes(got)
            if got!=expected:
                first = next(((i,x,y) for i,(x,y) in enumerate(zip(got,expected)) if x!=y),None)
                sys.exit('wire mismatch '+str((first,len(got),len(expected))))
    for path in [*Path('fixture').glob('*.py'), CUDA/'tests/paged.rs', Path('repo/adapters/sparkplug/source.sha256'),
                 *[Path('consumer/crates/sparkplug-core/src')/p for p in ('backend.rs','reference/paged.rs','reference/k11.rs','reference/k12.rs')]]:
        deps[str(path)] = digest(path.read_bytes())
    (out/'closure.json').write_text(json.dumps(deps,sort_keys=True,indent=2)+chr(10))
    verify()
    print('PASS paired K12 only, 36 baseline row reads, 9 prelaunch refusals, 12 prefix input row controls, 8 source mutation row controls')


if __name__ == '__main__':
    main()
