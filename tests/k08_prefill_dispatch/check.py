# SPDX-License-Identifier: Apache-2.0
"""K08 host launcher and queue error-path check. No kernel execution."""
from hashlib import sha256
from pathlib import Path
from itertools import product
from tempfile import TemporaryDirectory
import json
import os
import shlex
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIZE = 48 * 4 + 1024
CASES = [(*v, 0, 0, 0) for v in product((33, 48, 49, 96, 97, 120), (16, 11), (0, 8))]
CASES += [(49, 11, 0, *v) for v in product((0, 1), (0, 1), (1, 2))]
INPUT = ''.join(' '.join(map(str, case)) + '\n' for case in CASES).encode()
FAULTS = {
    'clean': None,
    'align8': ('% 16u != 0', '% 8u != 0'),
    'short_clear': ('2u * SPK_EXPERT_NEXT_BYTES', '1u * SPK_EXPERT_NEXT_BYTES'),
    'clear_in_capture': ('if (!rt->capturing)', 'if (true)'),
}


def digest(data):
    return sha256(data).hexdigest()


def predict(case, mode):
    rows, clamp, off, lane, capture, fail = case
    fast = not off or mode == 'align8'
    clear = fail and (not capture or mode == 'clear_in_capture')
    start = 128 + 256 * lane
    length = 128 if mode == 'short_clear' else 256
    image = bytearray([165]) * 1024
    if clear:
        image[start:start + length] = bytes(length)
    status = (5 if capture else 1) if fail else 0
    words = [status, fail or 3, int(bool(clear))]
    words += [start, length, lane + 1] if clear else [0] * 3

    # Fixed 12 experts and 48 simulated SMs. W1/W2 shared areas in bytes
    # include 26 queue-map words. Only the W2 prefill grid can be below cap.
    for stage in range(fail or 2):
        if fast:
            blocks = (48, min(48, 24 + 2 * (rows * 10 // 48)))[stage]
            launch = [21 + stage, blocks, 768, (83448, 77112)[stage]]
        else:
            launch = [141 + stage, 384, 128, (17512, 11368)[stage]]
        shape = [4096, 768] if not stage else [768, 4096]
        parts = [0, 1572864] if not stage else [1671168, 3244032]
        queues = [start + 128, start] if stage else [start, start + 128]
        scale = 16 if fast and clamp == 16 else 0
        words += launch + [rows] + shape + [12] + queues + [clamp, scale] + parts
    if not fail:
        words += [30, rows, 256, 3104, 768, 10, 0]
    return struct.pack('<48I', *(words + [0] * (48 - len(words)))) + image


def delta(clean, actual):
    changes = [i for i, (a, b) in enumerate(zip(clean, actual)) if a != b]
    return dict(cases=sorted({i // SIZE for i in changes}), bytes=len(changes),
                first=changes[0] if changes else None, sha256=digest(actual))


def oracle():
    expected = {key: b''.join(predict(case, key) for case in CASES) for key in FAULTS}
    summary = {k: delta(expected['clean'], data) for k, data in expected.items()}
    return expected, dict(input_sha256=digest(INPUT), results=summary)


def extract(consumer):
    for line in (HERE / 'consumer.sha256').read_text().splitlines():
        want, path = line.split()
        if digest((consumer / path).read_bytes()) != want:
            raise ValueError(f'wrong source: {path}')
    kernels = consumer / 'crates/sparkplug-cuda/kernels'
    general = (kernels / 'k06_experts.cu').read_text().splitlines(True)
    prefill = (kernels / 'k08_prefill.cu').read_text().splitlines(True)
    geo = ''.join(general[51:60] + general[910:917] + prefill[32:55]) + '}\n'
    runtime = (kernels.parent / 'shim/rt.cpp').read_text().splitlines(True)
    # spk_fail and spk_launched, including the production capture status.
    errors = ''.join(runtime[36:46] + runtime[113:118])
    shared = ''.join(general[956:970] + general[1050:1099] +
                     general[1101:1113] + general[1124:1130])
    pf = ''.join(prefill[311:353])
    files = {}
    for key, fault in FAULTS.items():
        text = pf
        if fault:
            old, new = fault
            if text.count(old) != 1:
                raise ValueError(old)
            text = text.replace(old, new)
        files[key] = (errors + 'namespace {\n' + shared + '\nnamespace {\n' + text).encode()
    return geo.encode(), files


def main():
    consumer = Path(sys.argv[1]).resolve()
    geo, sources = extract(consumer)
    expected, plan = oracle()
    plan['geometry'] = digest(geo)
    plan['dispatch'] = {k: digest(v) for k, v in sources.items()}
    if sys.argv[2:] == ['--predictions']:
        print(json.dumps(plan, indent=2))
        return
    if len(sys.argv) != 2 or plan != json.loads((HERE / 'expected.json').read_text()):
        raise ValueError('predictions do not match frozen file')
    cuda = consumer / 'crates/sparkplug-cuda'
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        save = work
        if 'K08_RECORDS' in os.environ:
            save = Path(os.environ['K08_RECORDS'])
            save.mkdir()
        (save / 'cases.txt').write_bytes(INPUT)
        (work / 'geometry.inc').write_bytes(geo)
        includes = [work, ROOT / 'adapters/sparkplug', ROOT / 'emu', ROOT / 'emu/include',
                    cuda / 'kernels', cuda / 'shim', cuda / 'include']
        for key, source in sources.items():
            (work / 'dispatch.inc').write_bytes(source)
            exe = work / key
            cmd = ['g++', '-std=c++17', '-O2', '-Wno-attributes', '-fno-fast-math',
                   '-ffp-contract=off', '-fno-strict-aliasing', '-MMD', '-MF', str(save / (key + '.d')),
                   *['-I' + str(d) for d in includes], str(HERE / 'probe.cpp'), '-o', str(exe)]
            print(shlex.join(cmd), flush=True)
            subprocess.run(cmd, check=True, timeout=15)
            print(key, digest(exe.read_bytes()), str(exe), '< cases.txt', flush=True)
            data = subprocess.run([exe], input=INPUT, stdout=subprocess.PIPE,
                                  check=True, timeout=3).stdout
            (save / (key + '.bin')).write_bytes(data)
            if data != expected[key]:
                i = next((i for i, (x, y) in enumerate(zip(expected[key], data)) if x != y),
                         min(len(data), len(expected[key])))
                raise ValueError(f'{key} mismatch, case {i // SIZE} byte {i % SIZE}')
            result = delta(expected['clean'], data)
            if key != 'clean' and not result['bytes']:
                raise ValueError('undetected fault')
            print(key, json.dumps(result))
    print('PASS 24 route calls, 8 injected failures, 3 detected mutations')


if __name__ == '__main__':
    main()
