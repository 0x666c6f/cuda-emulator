# SPDX-License-Identifier: Apache-2.0
"""Verify the frozen launch corpus and replay both valid and invalid forms."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROW = struct.Struct('<8I')
NAMES = ('dynamic', 'static', 'total.u32', 'aggr.u32', 'nsmid.u32',
         'total.b32', 'aggr.b32', 'nsmid.b32')
ILLEGAL = (
    ('mov.u32 %0, %%total_smem_size;', 'mov.u64 %0, %%total_smem_size;'),
    ('mov.b32 %0, %%nsmid;', 'mov.u16 %0, %%nsmid;'),
)


def capture(data):
    rows = list(ROW.iter_unpack(data))
    assert len(rows) == 3072
    return {'panel': hashlib.sha256(data).hexdigest(),
            'columns': {name: hashlib.sha256(b''.join(struct.pack('<I', row[i]) for row in rows)).hexdigest()
                        for i, name in enumerate(NAMES)}}


def freeze(native):
    data = {n: (native / (n+'-out') / 'pairs.bin').read_bytes() for n in ('normal','low','mutant')}
    assert data['normal'] == data['low']
    differences = dict.fromkeys(NAMES, 0)
    for i, (normal, faulty) in enumerate(zip(ROW.iter_unpack(data['normal']), ROW.iter_unpack(data['mutant']))):
        fixed = (0, 3, 129)[i // 1024]
        j = i % 1024
        bound = 101376 - fixed
        requested = j if j < 256 else bound - (j-256) if j < 512 else (j*1789) % bound
        combined = requested + fixed
        aligned = ((combined + 127) // 128) * 128
        expected = (requested, fixed, aligned, combined + 1024, 48, aligned, combined + 1024, 48)
        assert normal == expected, (i, normal, expected)
        assert faulty == (requested, fixed, combined, aligned + 1024, 47, *expected[5:]), (i, faulty)
        for k, before, after in zip(NAMES, normal, faulty):
            differences[k] += before != after
    assert {k for k,v in differences.items() if v} == set(NAMES[2:5])
    print(f'Independent launch oracle checked {3072*8:,} words per GB10 panel.', file=sys.stderr)
    return {**{k:capture(v) for k,v in data.items()}, 'changed':differences,
            'source':hashlib.sha256((HERE/'probe.cu').read_bytes()).hexdigest()}


def run(work, *argv, **opts):
    return subprocess.run(argv, cwd=work, timeout=180, **opts)


def main():
    cc, library, opt = sys.argv[1:]
    configured = json.loads((HERE/'gb10.json').read_text())
    assert configured['source'] == hashlib.sha256((HERE/'probe.cu').read_bytes()).hexdigest()
    flags = [cc, '-O'+opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE',
             '-fno-extern-tls-init', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY',
             '-pthread', '-I', ROOT/'emu', '-I', ROOT/'emu/include']
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        raw, out, exe = (work/x for x in ('raw.ii','out.ii','probe'))
        translate = [sys.executable,'-IB',ROOT/'tools/inline_ptx.py',raw,'-o',out,'--strict']
        for who in ('normal','mutant'):
            opts = ['-DMUTANT'] if who == 'mutant' else []
            run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX',
                *opts, HERE/'probe.cu','-o',raw,check=True)
            run(work, *translate,check=True)
            run(work, *flags,out,library,'-o',exe,check=True)
            run(work, exe,check=True)
            assert capture((work/'pairs.bin').read_bytes()) == configured[who], who
            if who == 'normal':
                for case, reason in [('missing','missing GB10 static shared-memory metadata'),
                                     ('limit','GB10 shared-memory allocation exceeds launch limit')]:
                    rejected = run(work,exe,case,capture_output=True,text=True)
                    assert rejected.returncode and reason in rejected.stderr, rejected.stderr
                original = raw.read_text()
                for before, after in ILLEGAL:
                    assert original.count(before)==1
                    raw.write_text(original.replace(before,after))
                    rejected = run(work,*translate,capture_output=True,text=True)
                    assert rejected.returncode==1 and 'unsupported PTX' in rejected.stderr, rejected.stderr
    print('GB10 register words and planted faults match across all 3,072 launches.')


if __name__ == '__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--freeze':
        print(json.dumps(freeze(Path(sys.argv[2])),indent=2))
    else:
        main()
