# SPDX-License-Identifier: Apache-2.0
import os,subprocess as sp,hashlib,time,json,sys,resource,shutil
from pathlib import Path as P
def h(f):return hashlib.sha256(P(f).read_bytes()).hexdigest()
def need(x):
    if not x:raise RuntimeError('invalid pin, environment or unexpected result')
def guard():
    for repo,pin in [('repo','3027f5c8b3de9acd27ca841453dba552c14bd560 91f118a67c1d13b8a8106d91dfe173db791f2cc3'),('consumer','daa208b9142bcdd594e85aae89a371ba24d63e94 f688c6de6ebe4e64ac78c69d02832eeffecf7f20')]:
        need(sp.check_output(['git','-C',repo,'log','-1','--format=%H %T']).decode().strip()==pin)
        need(not sp.check_output(['git','-C',repo,'status','--porcelain','--untracked-files=all']))
    cpus=len(os.sched_getaffinity(0)); load=os.getloadavg()[0]; free=shutil.disk_usage('.').free
    ram=int(P('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])*1024
    need(cpus>load+1 and free>20*2**30 and ram>12*2**30)
    return dict(cpus=cpus,load=load,free=free,ram=ram)
def run(name,cmd,seconds,data=b''):
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    log=dict(guard=guard(),start=time.time(),argv=['nice','-n','15',*cmd],timeout=seconds,cwd=os.getcwd())
    t=time.monotonic()
    p=sp.run(log['argv'],input=data,capture_output=True,timeout=seconds,env=dict(os.environ,SPARKPLUG_EMU_BLOCK_ORDER='ascending',TMPDIR=str(P('build').resolve())))
    log.update(exit=p.returncode,elapsed=time.monotonic()-t)
    for k,b in [('stdin',data),('stdout',p.stdout),('stderr',p.stderr)]:
        path=P('build')/(name+'.'+k)
        path.write_bytes(b);log[k]=[len(b),h(path)]
    P('build/'+name+'.json').write_text(json.dumps(log,indent=2))
    print(name,p.returncode,round(log['elapsed'],2),len(p.stdout),p.stderr.decode(errors='replace')[-600:],flush=True)
    p.check_returncode()
    return p.stdout
cuda=P('consumer/crates/sparkplug-cuda')
def compile_one(name,file,*args):
    flags='-std=c++17 -O2 -Wno-attributes -fno-fast-math -ffp-contract=off -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -MMD'.split()
    includes=['repo/adapters/sparkplug','repo/emu','repo/emu/include',*(str(cuda/d) for d in ['kernels','shim','include'])]
    run('cc-'+name,['g++',*flags,*args,*['-I'+d for d in includes],'-c',file,'-o','build/'+name+'.o'],90)
def link(name):
    run('ld-'+name,['g++',*['build/'+k+'.o' for k in [name,'runtime','cuda_emu']],'-Wl,--no-undefined','-o','build/'+name+'.exe'],20)
