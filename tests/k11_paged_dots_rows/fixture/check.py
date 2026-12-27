# SPDX-License-Identifier: Apache-2.0
"""Run from the parent of fixture/, repo/ and consumer/. Only local native CPU builds."""
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess as sp
import sys
import tempfile
from oracle import images, tables

PIN = {'repo': '3f33da9ececbcc37fb1ab4be999366eb57bbfde4 84420cce3249e613a20a6237d5b0d02aaa97a4f0',
       'consumer': 'daa208b9142bcdd594e85aae89a371ba24d63e94 f688c6de6ebe4e64ac78c69d02832eeffecf7f20'}
CUDA = Path('consumer/crates/sparkplug-cuda')
K11 = CUDA/'kernels/k11_dsa.cu'
ID = 'paged::a_slot_through_a_table_stores_selects_and_attends_as_without_one'
BATCH = 'paged::a_batch_of_slots_through_tables_equals_the_batch_without'
MUTATIONS = {
    'ctl_zero': ('p.ctl_stride = sizeof(SpkStepCtl);', 'p.ctl_stride = 0;'),
    'slot_zero': ('p.slot_stride = sizeof(SpkSlotView);', 'p.slot_stride = 0;'),
    'first_table': ('store ? spk_kv_row(sv, pos)', 'store ? spk_kv_row(p.slot, pos)'),
    'tile_zero': ('(p.first + g0) * d', '(p.first + 0u) * d'),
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
         and paged.read_text().splitlines()[550] == 'fn '+ID.split('::')[1]+'() {'
         and paged.read_text().splitlines()[616] == 'fn '+BATCH.split('::')[1]+'() {', 'selector')


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
    verify()
    out = Path(tempfile.mkdtemp(prefix='batch-',dir='.')).relative_to(Path.cwd())
    data, expected, offsets = images()
    print(json.dumps(dict(prefill=ID, batch=BATCH, shuf=tables('shuffled'), single=tables('prefill'), root=str(out), input_sha256=digest(data),
                          input_bytes=len(data), oracle_sha256=digest(expected), oracle_bytes=len(expected))), flush=True)
    (out/'input.bin').write_bytes(data)
    (out/'expected.bin').write_bytes(expected)
    (out/'offsets.json').write_text(json.dumps(offsets))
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
            start = source.index(' k_dsa_dots_rows(DsaP p)')
            end = source.index('if (a->ops & SPK_DSA_TOPK)', source.index('SpkStatus spk_k_dsa_index('))
            need(source[start:end].count(before) == 1, 'mutation ambiguous')
            folder = out/name
            folder.mkdir()
            (folder/K11.name).write_text(source[:start]+source[start:end].replace(before,after)+source[end:])
            extra = ['-I'+str(folder)]
            original, predicted, spans = images(name)
            need(data == original and offsets == spans and predicted != expected, 'invalid control')
            pos = next(i for i, (x,y) in enumerate(zip(predicted,expected)) if x!=y)
            print(json.dumps(dict(mutant=name, prediction=digest(predicted), first_byte=pos,
                                  expected=expected[pos], fault=predicted[pos])), flush=True)
        obj = compile_one('fixture/probe.cpp',name,extra)
        exe = out/(name+'.exe')
        run(['g++',obj,*core,'-Wl,--no-undefined','-o',exe],15)
        print(json.dumps(dict(executable=str(exe),sha256=digest(exe.read_bytes()))))
        for order in (['ascending','descending','seeded:7'] if name == 'baseline' else ['ascending']):
            got = run([exe],30,data,order)
            need(len(got)==len(expected),'truncated stream')
            bad = []
            for loc, step, layer, label, lo, hi in offsets:
                if got[lo:hi] != expected[lo:hi]:
                    i = next(i for i in range(lo,hi) if got[i]!=expected[i])
                    bad.append([loc, step, layer, label, i-lo-64, got[i], expected[i]])
            print(json.dumps(dict(name=name, order=order, mismatched_regions=len(bad), first=bad[:1])))
            if name == 'baseline':
                (out/(order.replace(':','-')+'.bin')).write_bytes(got)
                need(not bad, 'baseline mismatch '+str(bad[:6]))
            else:
                need(bad and got == predicted, 'unexpected mutant effect: '+str(bad[:6]))
                if name == 'first_table':
                    need(all(b[0]=='shuffled' and b[3][:2] in ('kv','ik') for b in bad), 'unrelated damage')
    for path in [*Path('fixture').glob('*.py'), CUDA/'tests/paged.rs', Path('repo/adapters/sparkplug/source.sha256'),
                 *[Path('consumer/crates/sparkplug-core/src')/p for p in ('numerics.rs','reference/common.rs','reference/k11.rs')]]:
        deps[str(path)] = digest(path.read_bytes())
    (out/'closure.json').write_text(json.dumps(deps,sort_keys=True,indent=2)+'\n')
    verify()
    print('PASS SHORT append only, 3 orders x (12 batch + 1 prefill), 5 refusals per order, 4 source mutants detected')


if __name__ == '__main__':
    main()
