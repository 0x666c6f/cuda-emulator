# SPDX-License-Identifier: Apache-2.0
"""K12 as a scalar program: attention of each head over the selected KV rows, from the published layout of a row.

A KV row is k as hd E4M3 codes, v as hd more, then one FP32 scale for each 128 channels of k, then the same for v. It shares
no code with the kernel, the emulator or the primitives. Products are exact in FP64 and every sum is rounded once (fsum)."""

import math
from operator import mul
import struct


def e4m3(code):
    """The value of a finite code: sign, four exponent bits of bias 7, three of mantissa."""
    e, m = code >> 3 & 15, code & 7
    if e == 15 and m == 7:
        raise ValueError("a NaN code")
    size = math.ldexp(8 + m, e - 10) if e else math.ldexp(m, -9)
    return -size if code & 128 else size


E4M3 = [None if c & 127 == 127 else e4m3(c) for c in range(256)]


def bf16(x):
    """x to the nearest BF16, ties to even, as a number."""
    if x == 0:
        return 0.0
    m, e = math.frexp(x)
    ulp = math.ldexp(1.0, max(e - 8, -133))
    return round(x / ulp) * ulp


def bf16_value(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def row_values(row, hd):
    """The keys and the values of a KV row as numbers."""
    groups = (hd + 127) // 128
    scales = struct.unpack(f"<{2 * groups}f", row[2 * hd:])
    return ([E4M3[row[c]] * scales[c // 128] for c in range(hd)],
            [E4M3[row[hd + c]] * scales[groups + c // 128] for c in range(hd)])


def record(position, capacity, table):
    """The KV row of a selected position, or None where there is none to read."""
    if position < 0 or position >= capacity:
        return None
    if table is None:
        return position
    page = table[position // 256]
    return None if page == 0xFFFFFFFF else page * 256 + position % 256


class Sums:
    """Per head: the largest score, the sum of exp(score - largest), that sum over each channel's values, and the same over
    their sizes, which is what an error of the weights is relative to."""

    def __init__(self, scores, values, hd):
        self.largest = max(scores, default=-math.inf)
        weights = [math.exp(s - self.largest) for s in scores]
        self.sum = math.fsum(weights)
        self.parts = [math.fsum(map(mul, weights, column)) for column in values] or [0.0] * hd
        self.sizes = [math.fsum(map(mul, weights, map(abs, column))) for column in values] or [0.0] * hd


def attend(q, rows, blocks, hd):
    """q: a list of hd numbers for each head. rows: (keys, values) for each selected entry in order, None for none. blocks: the
    entries of each block. Returns for each head the Sums of the whole row and those of each block."""
    result = []
    root = math.sqrt(hd)

    def columns(entries):
        return list(zip(*(rows[i][1] for i in entries)))

    entries = [[i for i in block if rows[i]] for block in blocks]
    whole = sum(entries, [])
    by_block = [columns(some) for some in entries] if len(blocks) > 1 else []
    values = columns(whole)
    for qh in q:
        score = {i: math.fsum(map(mul, qh, rows[i][0])) / root for i in whole}
        result.append((Sums([score[i] for i in whole], values, hd),
                       [Sums([score[i] for i in some], column, hd) for some, column in zip(entries, by_block)]))
    return result
