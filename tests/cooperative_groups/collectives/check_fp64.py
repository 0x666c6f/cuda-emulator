# SPDX-License-Identifier: Apache-2.0
"""Replay GB10 binary64 reductions and scans with a separate rational oracle."""
from fractions import Fraction
import hashlib
import itertools
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys

SIGN, INF, QUIET = 1 << 63, 0x7ff0000000000000, 1 << 51
ONE = 0x3ff0000000000000


def real(word):
    return struct.unpack('<d', struct.pack('<Q', word))[0]


def add(a, b):
    # The emulator's existing binary64 add chooses the second NaN first.
    for x in (b, a):
        if (x & ~SIGN) > INF:
            return x | QUIET
    if {a, b} == {INF, SIGN | INF}:
        return SIGN | INF | QUIET
    for x in (a, b):
        if (x & ~SIGN) == INF:
            return x
    exact = Fraction(real(a)) + Fraction(real(b))
    if not exact:
        return SIGN if a == b == SIGN else 0
    try:
        return struct.unpack('<Q', struct.pack('<d', float(exact)))[0]
    except OverflowError:
        return INF | (SIGN if exact < 0 else 0)


def expected(a, b, lane):
    rank = lane % 2
    x, y = (b, a) if rank else (a, b)
    # Short coalesced groups broadcast the last prefix, including its
    # choice of NaN payload and the first operand in a tie.
    if lane >= 32:
        x, y = b, a
    total = add(x, y)
    inc, exc = (total, a) if rank else (a, 0)
    low = y if real(y) < real(x) else x
    high = y if real(x) < real(y) else x
    return total, inc, exc, inc, exc, low, high, high if rank else a, exc


def inputs():
    edges = [0, 1, (1 << 52)-1, 1 << 52, 0x3ca0000000000000,
             ONE-1, ONE, ONE+1, INF-1, INF, INF+7, INF+QUIET+17]
    pairs = list(itertools.product(edges + [x | SIGN for x in edges], repeat=2))
    raw = b''.join(struct.pack('<QQ', a, b) for a, b in pairs)
    return pairs, raw


def check_oracle(data, pairs):
    for index, row in enumerate(struct.iter_unpack('<9Q', data)):
        a, b = pairs[index // 34]
        want = expected(a, b, index % 34)
        if row != want:
            raise ValueError(f'pair {a:016x} {b:016x} lane {index % 34}: {row} != {want}')


def compare(data, golden):
    if len(data) != len(golden):
        raise ValueError(f'wrong length {len(data)}, expected {len(golden)}')
    if data != golden:
        i = next(i for i, (x, y) in enumerate(zip(data, golden)) if x != y) // 8
        pair, row = divmod(i, 34 * 9)
        lane, op = divmod(row, 9)
        got = struct.unpack_from('<Q', data, i*8)[0]
        want = struct.unpack_from('<Q', golden, i*8)[0]
        raise ValueError(f'pair {pair} lane {lane} op {op}: {got:016x} != GB10 {want:016x}')


def main(binary, capture):
    pairs, raw = inputs()
    golden = Path(capture).read_bytes()
    if len(pairs) != 576 or hashlib.sha256(raw).hexdigest() != (
            'eb393014be46c4f2ade66df23b3e02556bd0549b65fa804ef1ecffabbbed9686'):
        raise ValueError('unexpected FP64 inputs')
    if len(golden) != 176256 * 8 or hashlib.sha256(golden).hexdigest() != (
            'ff644db8bbbce7448c780e77294d96cf96604b7329cc19fd5ca80ad1364e7378'):
        raise ValueError('unexpected FP64 capture')
    check_oracle(golden, pairs)
    for order in ('ascending', 'descending', 'seeded:17'):
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order)
        data = subprocess.check_output([binary], input=raw, timeout=30, env=env)
        compare(data, golden)
        # Flip just one payload bit in the last sparse inclusive sum (NaN).
        bad = bytearray(data)
        bad[-8 * 8] ^= 1
        try:
            compare(bad, golden)
        except ValueError as exc:
            if not str(exc).startswith('pair 575 lane 33 op 1:'):
                raise
        else:
            raise ValueError('corrupted FP64 result passed')
        print(f'{order}: all {len(data)//8} words matched GB10, corrupted scan rejected')

    modes = ('reduce', 'inclusive', 'exclusive')
    for mode in (*modes, *('sparse-' + op for op in modes), 'mutable'):
        p = subprocess.run([binary, mode], capture_output=True, timeout=10)
        if p.returncode != -signal.SIGABRT or b'dangling reference' not in p.stderr:
            raise ValueError(f'{mode}: missing reference diagnostic: {p.stderr!r}')
    print(f'{len(pairs)} ordered FP64 pairs, {len(data)//8} words and seven reference guards passed')


if __name__ == '__main__':
    if sys.argv[1:] == ['--inputs']:
        sys.stdout.buffer.write(inputs()[1])
    else:
        main(*sys.argv[1:])
