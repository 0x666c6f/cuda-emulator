# SPDX-License-Identifier: Apache-2.0
from build import P, cuda, h, json, need, compile_one, link, run, sys
b = P('build')
need(h(b/'freeze.json') == sys.argv[1])
seal = json.loads((b/'freeze.json').read_text())
for path, digest in seal['sha256'].items():
    need(h(path) == digest)
payload = (b/'scalar.stdout').read_bytes()[:40108032]+(b/'tail.bin').read_bytes()
compile_one('runtime','repo/adapters/sparkplug/runtime.cpp')
compile_one('cuda_emu','repo/emu/cuda_emu.cpp')
for name in ['clean','mutant']:
    clean = name == 'clean'
    compile_one(name,'fixture/probe.cpp',*([] if clean else ['-Ibuild']))
    deps = (b/(name+'.d')).read_text().split()
    need((str(cuda/'kernels/k06_experts.cu') in deps) == clean)
    need(('build/k06_experts.cu' in deps) != clean)
    link(name)
    cmd = ['build/'+name+'.exe']
    if clean:
        errors = run('refuse',cmd+['refuse'],15,payload).decode().splitlines()
        need([s.split()[:2] for s in errors] == [[label,str(code)] for label, code in [
            ('null_groups',4),('partial_record',4),('incomplete_group',4),('top_k_overflow',4),
            ('misaligned_h',2),('misaligned_records',2),('missing_norm',4)]])
    got = run(name,cmd,60,payload)
    expected = (b/(name+'.bin')).read_bytes()
    need(len(got) == len(expected))
    if got != expected:
        i = next(i for i,v in enumerate(expected) if v != got[i])
        raise SystemExit(f'{name} first offset {i}: expected {expected[i]:02x}, got {got[i]:02x}')
    need((got == (b/'clean.bin').read_bytes()) == clean)
    print(name, h(b/(name+'.stdout')), 'matches prediction')
