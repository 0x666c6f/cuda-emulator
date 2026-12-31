"""Replay GB10 predicate bits for natural lane-local and CTA-shared pointers."""

import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import inline_ptx

OPS = ('isspacep.local', 'isspacep.shared', 'isspacep.shared::cta', 'isspacep.shared::cluster')
PANELS = ('local start', 'local interior', 'local last byte',
          'own shared start', 'own shared last byte', 'peer lane shared interior')
INVALID = (('isspacep.local::cta', 64), ('isspacep.shared::gpu', 64))


def reject(ptxas=None):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / 'invalid.ptx'
        for op, bits in INVALID:
            snippet = (f'void f(unsigned r,unsigned long a) {{ {inline_ptx.MARKER} '
                       f'("{{ .reg .pred p; {op} p,%1; selp.u32 %0,1,0,p; }}" : "=r"(r) : "l"(a)); }}')
            try:
                inline_ptx.translate(snippet, strict=True)
            except inline_ptx.Refuse as exc:
                assert op in str(exc), exc
            else:
                raise AssertionError(op)
            if ptxas:
                path.write_text(
                    '.version 9.5\n.target sm_121a\n.address_size 64\n'
                    f'.visible .entry invalid(.param .u{bits} ptr) {{\n'
                    f'.reg .u{bits} base; .reg .pred p;\nld.param.u{bits} base,[ptr];\n'
                    f'{op} p,base;\nret;\n}}\n'
                )
                proc = subprocess.run([ptxas, '-arch=sm_121a', path, '-o', path.with_suffix('.cubin')],
                                      capture_output=True, text=True)
                assert proc.returncode and ('Parsing error' in proc.stderr or
                                            any(x in proc.stderr for x in ('Illegal modifier', 'Unknown modifier'))), proc.stderr


def oracle(fault=0):
    local = (1, 0, 0, 0)
    shared = (0, 1, 1, 1)
    cases = [local] * 3 + [shared] * 3
    if fault == 1:
        cases[0] = shared
    elif fault == 2:
        cases[3] = local
    return b''.join(struct.pack('<4I', *record) for record in cases) * 16


def run(compiler, lib, opt, include):
    meta = json.loads((HERE / 'per_form_map.json').read_text())
    assert meta['columns'] == list(OPS) and meta['panel_order'] == list(PANELS)
    assert hashlib.sha256((HERE / 'run.cu').read_bytes()).hexdigest() == meta['source_sha256']
    golden = (HERE / 'gb10_golden.bin').read_bytes()
    assert len(golden) == meta['bytes']
    assert hashlib.sha256(golden).hexdigest() == meta['sha256']
    assert golden == oracle(), 'GB10 disagrees with predicate truth table'
    reject()
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        raw = subprocess.check_output([
            compiler, '-x', 'c++', '-E', '-P', '-std=c++20', '-DCUDA_EMULATOR_TRANSLATE_PTX',
            f'-I{include}', f'-I{include / "include"}', str(HERE / 'run.cu'),
        ], text=True)
        lowered, report = inline_ptx.translate(raw, strict=True)
        assert not report['refused']
        assert [report['lowered'][op] for op in OPS] == [2, 1, 1, 1]
        cpp, exe, out = (work / name for name in ('lowered.ii', 'replay', 'out.bin'))
        cpp.write_text(lowered)
        subprocess.run([compiler, '-x', 'c++-cpp-output', '-std=c++20', f'-O{opt}', cpp,
                        '-x', 'none', lib, '-pthread', '-o', exe], check=True)
        for order in ('ascending', 'descending', 'seeded:7'):
            subprocess.run([exe, out], check=True, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order})
            assert out.read_bytes() == golden, order
        for number in (1, 2):
            proc = subprocess.run([exe, out, f'trap{number}'], capture_output=True)
            if number == 1:
                # Another lane's live stack address has an answer, as on a GB10 (tests/address_lanes).
                assert proc.returncode == 0 and b'isspacep' not in proc.stderr, (proc.returncode, proc.stderr)
            else:
                assert proc.returncode == -signal.SIGABRT and b'isspacep.local' in proc.stderr, proc.stderr
            subprocess.run([exe, out, f'fault{number}'], check=True)
            altered = oracle(number)
            assert altered != golden and out.read_bytes() == altered
        lanes_raw = subprocess.check_output([
            compiler, '-x', 'c++', '-E', '-P', '-std=c++20', '-DCUDA_EMULATOR_TRANSLATE_PTX',
            f'-I{include}', f'-I{include / "include"}', str(HERE / 'lanes.cu'),
        ], text=True)
        lanes_low, lanes_report = inline_ptx.translate(lanes_raw, strict=True)
        assert not lanes_report['refused'] and [lanes_report['lowered'][op] for op in OPS] == [1, 1, 1, 1]
        (work / 'lanes.ii').write_text(lanes_low)
        lanes_exe, lanes_out = work / 'lanes', work / 'lanes.bin'
        subprocess.run([compiler, '-x', 'c++-cpp-output', '-std=c++20', f'-O{opt}', work / 'lanes.ii',
                        '-x', 'none', lib, '-pthread', '-o', lanes_exe], check=True)
        # A GB10 answers local, and no shared space, for another lane's local variable.
        peer_local = struct.pack('<4I', 1, 0, 0, 0)
        assert peer_local != struct.pack('<4I', 0, 0, 0, 0)  # the old answer, global memory
        for order in ('ascending', 'descending', 'seeded:7'):
            subprocess.run([lanes_exe, lanes_out], check=True, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order})
            assert lanes_out.read_bytes() == peer_local, (order, lanes_out.read_bytes())
    print('Four isspacep spellings matched 1,536 bytes; six panels, three orders, '
          'two ptxas refusals, one trap, another lane\'s local address as on a GB10 and two wrong-source faults')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.argv[1] == '--ptxas':
        reject(sys.argv[2])
        print('Two unsupported address-space suffixes refused')
    else:
        run(*sys.argv[1:4], Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / 'emu')
