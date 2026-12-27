# SPDX-License-Identifier: Apache-2.0
"""python3 -IB tests/k03_commit_row/check.py /path/to/sparkplug"""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from oracle import fixture, N, G

FLAGS = ('g++ -std=c++17 -O1 -Wno-attributes -U_FORTIFY_SOURCE -fno-strict-aliasing '
         '-fno-extern-tls-init -ffp-contract=off -fno-fast-math -DSPK_L2HINT_K03=0 '
         '-DSPARKPLUG_EMU_INT_AS_FLOAT -Iadapters/sparkplug -Iemu -Iemu/include '
         '-Itests/k03_int_mma -Ikernels -Ishim -Iinclude').split()
SOURCES = ['probe.cpp', 'emu/api.cpp', 'emu/cuda_emu.cpp', 'adapters/sparkplug/runtime.cpp']
FROZEN = ['0493ec4175aea3858f8956b952d0ecee064c329b88d4754fcacabcef248c4e14',
          '8a2ef9a7431bfe6919a9c8b52bb3bcb46082c2e780a93c1554619c8df091c83a',
          'ef02f197a999d3bf682b32b1639801ad0fe6d26efb93106baf28721b013f01be',
          '7c728f19180b35adc76002c515eb9270a1458184c6e9441ed63b6a3806558b4d']


def need(ok, what):
    if not ok:
        raise SystemExit(f'FAIL {what}')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stage(work):
    pins = json.loads((HERE / 'pins.json').read_text())
    for name, root in [('emulator', HERE.parents[1]), ('consumer', Path(sys.argv[1]))]:
        for path, want in pins[name]['sha256'].items():
            data = (root / path).read_bytes()
            need(sha(data) == want, path)
            out = work / path.removeprefix('crates/sparkplug-cuda/')
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
    (work / 'probe.cpp').write_bytes((HERE / 'probe.cpp').read_bytes())


def build(work, binary):
    if binary == 'fault':
        # Two independent index faults in a temporary copy only. Preserve instruction lines.
        src = work / 'kernels/k03_linear.cu'
        lines = src.read_text().splitlines(True)
        for i, bad in [(235, 'wrong_x'), (334, 'wrong_y')]:
            need(lines[i-1].count('row0') == 1, i)
            lines[i-1] = lines[i-1].replace('row0', f'({bad} ? 0u : row0)')
        src.write_text(''.join(lines))
    cmd = FLAGS + SOURCES + ['-o', binary]
    subprocess.run(cmd, check=True, timeout=40, cwd=work)
    print(json.dumps(dict(command=cmd, binary=sha((work / binary).read_bytes()),
                          kernel=sha((work / 'kernels/k03_linear.cu').read_bytes()))), flush=True)


def check(work):
    stage(work)
    data, rows = fixture()
    need(list(map(sha, [data] + rows)) == FROZEN, 'input or oracle drift')
    width = N * 4
    empty = bytes(width)
    guard = b'\xa5' * 128
    need(len(set(rows + [empty])) == 4, 'row collision')
    build(work, 'actual')

    def call(commit, seed, mode='run', inp=data, code=0):
        binary = './fault' if mode in ('x', 'y') else './actual'
        cmd = [binary, str(commit), str(seed), mode]
        order = 'ascending' if seed == 1 else 'descending'
        result = subprocess.run(cmd, input=inp, cwd=work, capture_output=True, timeout=15,
                                env=dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER=order))
        text = result.stderr.decode().strip()
        need(result.returncode == code, (cmd, result.returncode, text[:400]))
        record = dict(command=cmd, order=order, rc=code, input_sha256=sha(inp), diagnostic=text[:250])
        if mode in ('run', 'x', 'y') and not code:
            need(text == ('0 85 86 786432' if seed == 1 else '85 0 86 786432'), text)
            need(len(result.stdout) == 256 + width * 3 and result.stdout[:128] == result.stdout[-128:] == guard,
                 'guard bytes')
            body = result.stdout[128:-128]
            expected = [empty] * 3
            expected[commit] = rows[commit]
            signature = [empty] * 3
            signature[0 if mode == 'y' else commit] = rows[0 if mode == 'x' else commit]
            need(body == b''.join(signature), ('unexpected output', cmd, sha(body)))
            reference = b''.join(expected)
            counts = [sum(body[j:j+4] != reference[j:j+4] for j in range(i, i + width, 4))
                      for i in range(0, len(body), width)]
            need(any(counts) == (mode != 'run'), ('fault escaped', cmd))
            record.update(mismatch_words=counts, expected=sha(reference), observed=sha(body))
        else:
            need(not result.stdout, 'unexpected output on refusal')
            if mode == 'unmapped':
                need('an instruction the emulator does not have' in text, text)
        print(json.dumps(record), flush=True)

    call(2, 1, 'missing')
    call(3, 1, code=2)
    for off in (G * 256 + 32, G * 288 + 8):
        dirty = bytearray(data)
        dirty[off] ^= 1
        call(0, 1, inp=dirty, code=3)
    call(0, 1, 'unmapped', code=-signal.SIGABRT)
    for seed in (1, 2):
        for commit in (0, 2):
            call(commit, seed)
    build(work, 'fault')
    call(2, 1, 'x')
    call(2, 1, 'y')
    print('PASS 4 exact synthetic CPU calls, 2 detected faults, 5 refusal checks')


if __name__ == '__main__':
    need(len(sys.argv) == 2, __doc__)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix='commit-row-') as tmp:
        check(Path(tmp))
