# SPDX-License-Identifier: Apache-2.0
"""Run from the directory with above.bin, fixture/, repo/ and consumer/. Only local native CPU builds."""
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
MUTATIONS = {
    'wrap256': ('at = spk_kv_row(sv, (uint64_t)s);','at = spk_kv_row(sv, s == 256 ? 0u : (uint64_t)s);'),
    'prefix': ('const int32_t s = i < p.topk ? sel[i] : -1;\n      const int32_t ok = smqa_row', 'const int32_t s = i < p.topk ? (int32_t)i : -1;\n      const int32_t ok = smqa_row'),
    'merge8': ('if (w != 0.0f) acc =', 'if (w != 0.0f && b0+i != 8u) acc ='),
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
    buf = Path('above.bin').read_bytes()
    need(len(buf)==9312+304*336 and digest(buf)=='51ebe3d818e20c8fc62d994bb1683d4cc37d2c41a950ae351f52be4dbcab6a51','SHORT saved input')
    rows = [buf[i:i+336] for i in range(9312,len(buf),336)]
    tables = {'flat':[], 'identity':list(range(6)), 'shuffled':[1,3,2,0,8,5]}
    @lru_cache(None)
    def predict(end,split,fault):
        return oracle(buf[(end-300)*1600:(end-299)*1600],rows,picks[end],split,fault)
    refusals = {
        'slot': (5,99,0,0,'K12: SMQA needs the active-slot record'),
        'selection': (1,99,0,0,'K12: empty geometry or null buffer'),
        'entry': (4,99,0,2,'K12: 1 rows are not whole entries of 2'),
        'unaligned': (4,0,4,0,'K12: qkv and parts must be 8-byte aligned, out 4-byte aligned'),
    }
    def case(layout,end,split,fault,reject=None):
        null,skewed,skew,per,msg = refusals[reject] if reject else (4,99,0,0,'')
        room = ROOM if split else 0
        q = buf[(end-300)*1600:(end-299)*1600]
        sel = ranked[end]
        head = words(0,1,0,3,160,300,0,room,per,0,133,null,skewed,skew,0,336,1)
        output, parts = bytes([119])*960, bytes(room*4)
        head += b''.join(map(sized,[q,sel,output,parts]))
        table = tables[layout]
        slot = pack('<Q',1536)+sized(words(*table)+bytes([255])*104 if table else b'')
        slot += pack('<QII',(9 if layout=='shuffled' else 6)*256*336,0,len(rows))
        for pos,row in enumerate(rows):
            rec = 256*table[pos//256]+pos%256 if table else pos
            slot += words(rec)+row
        trace = words(0) if reject else (words(2,0,1,10,2,1,3) if split else words(1,0,1,1))
        if not reject:
            output,parts = predict(end,split,fault)
        reply = words(4 if reject else 0,1)+sized(msg.encode())+trace+sized(output)+sized(parts)
        return head+slot, reply, output, parts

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
    from rank import selection
    from struct import unpack
    sel_input, sel_expected, detail = selection(buf,tables)
    sel_bytes = 24*1536*4+4800+512
    print(json.dumps(dict(ranks=detail,selector_in=digest(sel_input),selector_out=digest(sel_expected))))
    need([v['excluded'] for v in detail[:2]]==[[4],[4,15]],'wrong SHORT query')
    sel_obj = compile_one('fixture/select.cpp','select')
    exe = out/'select.exe'
    run(['g++',sel_obj,*core,'-Wl,--no-undefined','-o',exe],15)
    print(json.dumps(dict(executable=str(exe),sha256=digest(exe.read_bytes()))))
    (out/'select.expected').write_bytes(sel_expected)
    ranked = {}
    for order in ['ascending','descending','seeded:7']:
        actual = run([exe],30,sel_input,order)
        (out/('select-'+order.replace(':','-')+'.actual')).write_bytes(actual)
        if actual != sel_expected:
            sys.exit('selector mismatch '+str(next(((i,x,y) for i,(x,y) in enumerate(zip(actual,sel_expected)) if x!=y),None)))
        for j,layout in enumerate(tables):
            for r in (300,301):
                start = (j+1)*sel_bytes-128-4800+1200*(r-300)
                native = actual[start:start+1200]
                need(ranked.setdefault(r,native)==native,'selection varies')
    picks = {r:list(unpack('<300i',data)) for r,data in ranked.items()}
    for r,seq in picks.items():
        need(seq.index(256)==256-(r-299),'256 split index')
        print(json.dumps(dict(row=r,index_256=seq.index(256),range7=seq[252:256],range8=seq[256:260],sel_sha=digest(ranked[r]))))
    for name in ('baseline', *MUTATIONS):
        extra = []
        if name != 'baseline':
            before, after = MUTATIONS[name]
            source = K11.read_text()
            need(source.count(before)==(2 if name=='prefix' else 1), 'source mutant must be unique')
            folder = out/name
            folder.mkdir()
            (folder/K11.name).write_text(after.join(source.rsplit(before,1)))
            extra = ['-I'+str(folder)]
        specs = [(layout,r,split,None) for layout in (tables if not extra else ['shuffled'])
                 for r in (300,301) for split in (False,True)]
        if not extra:
            specs += [('shuffled',301,True,key) for key in refusals]
        data,expected = bytearray(words(len(specs))),bytearray()
        for layout,r,split,reject in specs:
            args,reply,value,parts = case(layout,r,split,name,reject)
            data.extend(args)
            expected.extend(reply)
            if reject:
                continue
            original,control = predict(r,split,'baseline')
            change = name!='baseline' and (name!='merge8' or split)
            need((original!=value)==change,'insensitive output')
            need((control!=parts)==(change and split and name!='merge8'),'insensitive parts')
            changed = []
            if split:
                for j in range(10):
                    spans = [(8*(10*h+j),8) for h in range(3)]+[(256+1920*j,1920)]
                    if any(control[a:a+n]!=parts[a:a+n] for a,n in spans):
                        changed.append(j)
                if name=='wrap256':
                    need(changed==[7], 'logical 256 outside split 7')
            first = next(([i,x,y] for i,(x,y) in enumerate(zip(original,value)) if x!=y),None)
            print(json.dumps(dict(model=name,layout=layout,row=r,split=split,out_sha=digest(value),
                                  parts_sha=digest(parts),first=first,changed_blocks=changed)))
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
    print('PASS 3 x (12 SHORT reads + 4 refusals) and 3 x 4 source mutation controls')


if __name__ == '__main__':
    main()
