#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The greedy pick of Sparkplug's unchanged K14 over the slices of a row, on the CPU emulator.

  check.py --sparkplug REPOSITORY [--mutate] [--sanitize] [-O LEVEL]

See README.md. Exit status: 0 pass, 1 fail.
"""
import argparse
from array import array
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from k14_weights.check import FILES, PIN, ROOT, require  # the pins only

# Of the logits of the consumer's own test and of its 72 tokens, as "%d\n" each. frozen.py makes both.
FROZEN_DATA = 'e1c84e41af3cda953eb9b712f41cc48b67e8fd9fa11bcf0d33e9acd66f14d318'
FROZEN = 'f7f023c868bf09cb2428f7fc737ee61249e107ca58f60217654240874183d98d'
RUNS = ('ascending', 1), ('descending', 2), ('seeded:17', 3)
IMAGE = 32 + 4096 + 512
SENTINEL = 0xa5a5a5a5
NONE = (float('-inf'), 0xffffffff, 0xff800000)  # value, id, bits of the value: nothing picked
STALE = (struct.unpack('f', b'\xa5' * 4)[0], SENTINEL, SENTINEL)
GAP = array('f', [1e30] * 64)

# Each: the file, the text, its replacement. `picks` says what each gives.
FAULTS = {
    'ties': ('argmax.cuh', 'b.v == a.v && b.id < a.id', 'b.v == a.v && b.id > a.id'),
    'floor': ('k14_sample.cu', '(a->vocab + n_parts - 1u) / n_parts', 'a->vocab / n_parts'),
    'no end': ('k14_sample.cu', '(per < vocab - lo ? lo + per : vocab)', 'lo + per'),
    'row': ('k14_sample.cu', 'logits + (uint64_t)blockIdx.y * vocab;', 'logits;'),
    'stride': ('k14_sample.cu', 'blockIdx.y * SPK_PICK_PARTS + blockIdx.x', 'blockIdx.y * gridDim.x + blockIdx.x'),
    'last slice': ('k14_sample.cu', 'i < n_parts; i += blockDim.x', 'i + 1u < n_parts; i += blockDim.x'),
    'NaN first in a slice': ('k14_sample.cu', 'best = block_fold_pick(best, red);\n  if', 'best = pick_or_first(block_fold_pick(best, red), Pick{row[lo], lo});\n  if'),
    'no NaN first': ('k14_sample.cu', 'return pick_or_first(block_fold_pick(best, red), Pick{lg[0], 0u});', 'return block_fold_pick(best, red);'),
}
# Each must give a wrong value in every one of the RUNS. Which one depends on the order of the threads.
ORDERED = {
    'no barrier before the fold of the warps': ('argmax.cuh', '= best;\n  __syncthreads();', '= best;'),
    'no barrier behind the fold of the warps': ('argmax.cuh', '  __syncthreads();\n  return all;', '  return all;'),
}


# ---- what a call must write ----

def slices_of(call):
    sms, rows, vocab, _, direct = call
    return direct or max(1, min(-(-vocab // 4096), -(-sms // rows), 64))


def fold(picks, fault):
    """The largest value that is a number, the lower id first; NONE takes part."""
    sign = 1 if fault == 'ties' else -1
    return max((p for p in (NONE, *picks) if p[0] == p[0]), key=lambda p: (p[0], sign * p[1]))


def one(data, bits, start, lo, hi, fault):
    values = data[start + lo:start + hi]
    numbers = [x for x in values if x == x]
    pick = NONE
    if numbers:
        top = max(numbers)
        i = len(values) - 1 - values[::-1].index(top) if fault == 'ties' else values.index(top)
        pick = fold([(top, lo + i, bits[start + lo + i])], fault)
    if fault == 'NaN first in a slice' and (values[0] != values[0] or pick is NONE):
        pick = values[0], lo, bits[start + lo]
    return pick


def picks(data, bits, call, fault=''):
    """The 8 tokens and 512 picks of a call, slice by slice, with one fault."""
    _, rows, vocab, at, _ = call
    n = slices_of(call)
    per = vocab // n if fault == 'floor' else -(-vocab // n)
    parts, tokens = [STALE] * 512, [SENTINEL] * 8
    for r in range(rows):
        for b in range(n):
            lo = b * per
            hi = lo + per if fault == 'no end' else max(lo, min(lo + per, vocab))
            parts[r * (n if fault == 'stride' else 64) + b] = one(data, bits, at + (0 if fault == 'row' else r * vocab), lo, hi, fault)
    for r in range(rows):
        first = data[at + r * vocab]
        best = fold(parts[64 * r:64 * r + n - (fault == 'last slice')], fault)
        tokens[r] = 0 if fault != 'no NaN first' and (first != first or best is NONE) else best[1]
    return tokens, parts


def scan(data, call):
    """The rule of the consumer's test: in the order of the ids, a logit replaces the pick only when it is larger."""
    _, rows, vocab, at, _ = call
    return [max(range(vocab), key=data[at + r * vocab:at + (r + 1) * vocab].__getitem__) for r in range(rows)]


def control(call, poison):
    _, rows, _, _, _ = call
    ctl = bytearray([0x55 if poison else 0] * 512)
    struct.pack_into('<II', ctl, 16, rows, rows - 1)
    struct.pack_into('<ff', ctl, 88, 0.0, 1.0)
    if poison:
        struct.pack_into('<I', ctl, 332, 0xffffffff)
    return bytes(ctl)


def expected(path, calls, poison, fault=''):
    """The images of some calls, and whether the slices and the scan agree on every token."""
    raw = Path(path).read_bytes()
    data, bits = array('f', raw), array('I', raw)
    images, agree = [], True
    for call in calls:
        tokens, parts = picks(data, bits, call, fault)
        agree &= bool(fault) or tokens[:call[1]] == scan(data, call)
        ctl = bytearray(control(call, poison))
        ctl[332] &= 0xfe  # the overflow of an earlier step is cleared, nothing else changes
        images.append(struct.pack('<8I', *tokens) + struct.pack('<1024I', *(x for _, i, b in parts for x in (b, i))) + ctl)
    return images, agree


# ---- the calls: (SMs, rows, vocabulary, first logit, slices or 0) ----

def consumer_calls():
    """tests/sample.rs, the_greedy_pick_over_slices_of_a_row_is_the_pick_of_the_whole_row"""
    calls, at = [], 64
    for vocab in 4096, 8193, 65536, 196609, 262144, 262145:
        for case in range(6):
            rows = 1 + case % 3
            calls.append((48, rows, vocab, at, 0))
            at += rows * vocab + 64
    return calls


def edge_calls():
    rng = random.Random(0x14)
    inf, nan = float('inf'), float('nan')
    data, calls = array('f', GAP), []

    def row(vocab):
        kind = rng.randrange(8)
        if kind == 0:
            return [rng.choice((-1.0, -0.0, 0.0))] * vocab
        if kind == 1:
            return [float(i) for i in range(vocab)]
        if kind == 2:
            return [-float(i) for i in range(vocab)]
        some = ((-1.0, -0.0, 0.0), (nan, -1.0, 2.0), (nan, nan, nan, -inf), (inf, -inf, nan, 1.0), (-inf, -inf, -inf, nan, -3.0))[kind - 3]
        out = rng.choices(some, k=vocab)
        if kind % 2 and vocab > 1:  # a highest value once, or twice
            for _ in range(rng.randrange(1, 3)):
                out[rng.randrange(vocab)] = 7.0
        if rng.randrange(4) == 0:
            out[0] = nan
        return out

    def add(sms, vocab, rows, slices=0):
        calls.append((sms, len(rows), vocab, len(data), slices))
        for r in rows:
            data.extend(r)
        data.extend(GAP)

    for vocab in (1, 2, 3, 31, 32, 33, 1023, 1024, 1025, 2047, 2049, 4095, 4096, 4097, 5121, 8191, 8192, 8193, 12289, 20481):
        for sms in 1, 2, 20, 48:
            add(sms, vocab, [row(vocab) for _ in range(rng.randrange(1, 9))])
    for vocab in 8193, 20481:  # not a number but for the first and one more
        rows = [[-5.0] + [nan] * (vocab - 1) for _ in range(8)]
        for r in rows:
            r[rng.randrange(1, vocab)] = -3.0
        add(48, vocab, rows)
    up = [float(i) for i in range(143001)]
    add(512, 143001, [up, [-x for x in up]] * 4)  # 35 slices: the second warp of the fold holds the pick
    add(200, 270001, [row(270001) for _ in range(2)])  # 66 slices by size, 100 by SMs: the 64 there is room for
    add(512, 40961, [row(40961) for _ in range(8)])
    for slices, vocab in (64, 1), (64, 10), (64, 65), (7, 22), (33, 100), (64, 4097), (3, 3000), (1, 5000):
        add(1, vocab, [row(vocab) for _ in range(8)], slices)  # most leave slices empty
    for first in range(0, 1024, 8):  # each thread holds the pick once
        rows = [[-2.5] * 1024 for _ in range(8)]
        for i, r in enumerate(rows):
            r[first + i] = -1.25
        add(48, 1024, rows)
    return data, calls


# ---- building and running ----

def sources(repository, folder):
    for name, digest in FILES.items():
        raw = subprocess.check_output(['git', '--no-replace-objects', '-C', repository, 'show', f'{PIN}:crates/sparkplug-cuda/{name}'], timeout=30)
        require(hashlib.sha256(raw).hexdigest() == digest, f'{name} is not the pinned one')
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_bytes(raw)


def compile_(flags, source, out):
    p = subprocess.run([*flags, '-c', source, '-o', out], capture_output=True, text=True, timeout=120)
    require(not p.returncode, f'{source}:\n{p.stderr}')
    return out


def link(flags, objects, kernels, folder):
    probe = compile_([flags[0], '-I', kernels, *flags[1:]], HERE / 'probe.cpp', folder / 'probe.o')
    subprocess.run([*flags, *objects, probe, '-o', folder / 'probe'], check=True, timeout=120)
    return folder / 'probe'


def launch(probe, data, calls, poison, order, seed):
    env = {'PATH': os.environ['PATH'], 'SPARKPLUG_EMU_BLOCK_ORDER': order, 'CUDA_VISIBLE_DEVICES': ''}
    p = subprocess.run([probe, data, str(seed)], input=b''.join(struct.pack('<5I', *c) + control(c, poison) for c in calls), capture_output=True, timeout=120, env=env)
    require(not p.returncode and not p.stderr and len(p.stdout) == IMAGE * len(calls), f'the probe: {p.returncode} {p.stderr.decode()}')
    return [p.stdout[i:i + IMAGE] for i in range(0, len(p.stdout), IMAGE)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sparkplug', required=True)
    parser.add_argument('--mutate', action='store_true')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('-O', default='2', dest='level')
    args = parser.parse_args()
    require(sys.byteorder == 'little', 'a little-endian host')

    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(8) as pool, ProcessPoolExecutor(8) as processes:
        tmp = Path(tmp)
        processes.submit(int).result()  # forks all eight now: a later fork would hold the pipes of a running probe open
        sources(args.sparkplug, tmp)
        flags = ['g++', '-std=c++17', f'-O{args.level}', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init', '-ffp-contract=off']
        flags += ['-fsanitize=undefined', '-fno-sanitize-recover=all'] if args.sanitize else []
        for path in (ROOT / 'adapters/sparkplug', ROOT / 'emu', ROOT / 'emu/include', tmp / 'kernels', tmp / 'include', tmp / 'shim'):
            flags += ['-I', path]
        common = list(pool.map(lambda x: compile_(flags, *x), ((ROOT / 'emu/cuda_emu.cpp', tmp / 'emu.o'), (ROOT / 'emu/api.cpp', tmp / 'api.o'),
                                                              (ROOT / 'adapters/sparkplug/runtime.cpp', tmp / 'runtime.o'))))
        probe = link(flags, common, tmp / 'kernels', tmp)
        subprocess.run([probe, 'consumer', tmp / 'consumer'], check=True, timeout=60)
        require(hashlib.sha256((tmp / 'consumer').read_bytes()).hexdigest() == FROZEN_DATA, 'the logits of the consumer test')
        data, second = edge_calls()
        (tmp / 'edge').write_bytes(data.tobytes())
        for name, calls, poison in ('consumer', consumer_calls(), False), ('edge', second, True):
            jobs = [pool.submit(launch, probe, tmp / name, calls, poison, *run) for run in RUNS]
            models = [processes.submit(expected, tmp / name, calls[i::12], poison) for i in range(12)]
            want = [b''] * len(calls)
            for i, job in enumerate(models):
                want[i::12], agree = job.result()
                require(agree, f'{name}: the slices and the scan differ')
            if name == 'consumer':
                tokens = [t for c, image in zip(calls, want) for t in struct.unpack('<8I', image[:32])[:c[1]]]
                require(len(tokens) == 72 and hashlib.sha256(b''.join(b'%d\n' % t for t in tokens)).hexdigest() == FROZEN, 'the frozen tokens')
            for run, job in zip(RUNS, jobs):
                for c, x, y in zip(calls, job.result(), want):
                    if x != y:
                        sys.exit(f'FAIL: {name} {c}, {run}: byte {next(i for i in range(IMAGE) if x[i] != y[i])} of the image')
            print(f'{name}: {len(calls)} calls, {sum(c[1] for c in calls)} rows, {sum(c[1] * slices_of(c) for c in calls)} slices exact in {len(RUNS)} schedules')

        if args.mutate:
            chosen = [i for i, c in enumerate(second) if not c[4] and (c[2] != 1024 or c[1] != 8 or i % 16 == 0)]
            short, right = [second[i] for i in chosen], [want[i] for i in chosen]
            models = {name: processes.submit(expected, tmp / 'edge', short, True, name) for name in FAULTS}

            def fault(name):
                file, old, new = FAULTS.get(name) or ORDERED[name]
                folder = tmp / name.replace(' ', '_')
                shutil.copytree(tmp / 'kernels', folder)
                text = (folder / file).read_text()
                require(text.count(old) == 1, f'no single place for {old!r}')
                (folder / file).write_text(text.replace(old, new))
                built = link(flags, common, folder, folder)
                return [launch(built, tmp / 'edge', short, True, *run) for run in RUNS]
            done = {name: pool.submit(fault, name) for name in (*FAULTS, *ORDERED)}
            for name in FAULTS:
                wanted, _ = models[name].result()
                require(all(got == wanted for got in done[name].result()), f'{name}: not the predicted values')
                wrong = sum(a[:32] != b[:32] for a, b in zip(wanted, right))
                require(wrong, f'{name}: no token shows it')
                print(f'{name}: wrong tokens in {wrong} of {len(short)} calls, all as predicted')
            for name in ORDERED:
                seen = [sum(a[:32] != b[:32] for a, b in zip(got, right)) for got in done[name].result()]
                require(all(seen), f'{name}: not seen, {seen}')
                print(f'{name}: wrong tokens in {seen} calls')
    print('PASS')


if __name__ == '__main__':
    main()
