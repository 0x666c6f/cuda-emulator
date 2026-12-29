#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Analyze two distinct GB10 launch inputs and the repeat of the first.

Only compares the diagnostic capture with itself. No emulation of opaque
register bits. Pass three directories containing counts.in and counts.out.
"""
from pathlib import Path
import struct
import sys


def need(ok):
    if not ok:
        raise SystemExit('capture differs from the GB10 register observation')


def read(folder):
    inputs = (Path(folder) / 'counts.in').read_bytes()
    outputs = (Path(folder) / 'counts.out').read_bytes()
    need(len(inputs) == 8 * (1 << 20) and len(outputs) == len(inputs) * 3)
    return inputs, outputs


def pairs(run):
    a, b = run
    return zip(struct.iter_unpack('<II', a), struct.iter_unpack('<QQII', b))


def compare(first, other, repeat):
    a = read(first)
    b = read(other)
    need(a == read(repeat))
    changed = 0
    for ((n, d), (s, u, p, f)), ((m, e), (t, v, q, g)) in zip(pairs(a), pairs(b)):
        need(n == m and bool(d) == bool(e))
        need(s == t and u >> 32 == v >> 32)
        need(p == q == (n if n > 1 else 0) and f == g == (n <= 2))
        if n > 1:
            need((u & 0xffffffff, v & 0xffffffff) == (d, e))
        need((u != v) == (n > 1 and d != e))
        changed += u != v
    need(changed == 524287)
    print(changed, 'opaque token differences. All defined observations matched.')


if __name__ == '__main__':
    compare(*sys.argv[1:])
