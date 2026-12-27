#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The two frozen digests of check.py, without the emulator or the probe: the logits of the consumer's test and its rule, in plain Python."""
from array import array
from concurrent.futures import ProcessPoolExecutor
import hashlib
import struct

A, C, MASK = 6364136223846793005, 1442695040888963407, 2**64 - 1
NAN, INF = float('nan'), float('inf')


def jump(s, n):
    """The generator n steps on."""
    a, c = A, C
    while n:
        if n & 1:
            s = (s * a + c) & MASK
        a, c, n = a * a & MASK, (c * a + c) & MASK, n >> 1
    return s


def single(x):
    return struct.unpack('f', struct.pack('f', x))[0]


def case(job):
    vocab, kind, s = job
    logits, tokens = array('f'), []
    for _ in range((1 + kind % 3) * vocab):
        total = 0.0
        for _ in range(4):
            s = (s * A + C) & MASK
            total = single(total + (s >> 40) / 2**24)
        logits.append(single(total - 2.0))
    for r in range(1 + kind % 3):
        s = jump(s, 1)
        a = (s >> 11) % vocab
        s = jump(s, 1)
        b = (s >> 11) % vocab
        row = logits[r * vocab:(r + 1) * vocab]
        if kind in (2, 4):
            row = array('f', [NAN if kind == 2 else -INF]) * vocab
        if kind == 5:
            row = array('f', (single(-abs(x) - 1.0) for x in row))
        for i, x in (((a, 9.0), (b, 9.0)), ((vocab - 1, 9.0),), ((0, -5.0), (a, -INF), (b, -3.0)), ((0, NAN), (a, 9.0)), (), ((a, -0.0), (b, 0.0)))[kind]:
            row[i] = x
        logits[r * vocab:(r + 1) * vocab] = row
        pick = 0
        for i in range(1, vocab):
            if row[i] > row[pick]:
                pick = i
        tokens.append(pick)
    return logits.tobytes(), tokens


def main():
    jobs, s = [], 77
    for vocab in 4096, 8193, 65536, 196609, 262144, 262145:
        for kind in range(6):
            jobs.append((vocab, kind, s))
            s = jump(s, (1 + kind % 3) * (4 * vocab + 2))
    gap = struct.pack('f', 1e30) * 64
    data, tokens = hashlib.sha256(gap), hashlib.sha256()
    with ProcessPoolExecutor(8) as pool:
        for logits, picks in pool.map(case, jobs):
            data.update(logits + gap)
            tokens.update(b''.join(b'%d\n' % x for x in picks))
    print('FROZEN_DATA', data.hexdigest())
    print('FROZEN', tokens.hexdigest())


if __name__ == '__main__':
    main()
