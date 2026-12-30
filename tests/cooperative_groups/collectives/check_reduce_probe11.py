# SPDX-License-Identifier: Apache-2.0
"""Check each lane's reduction, including raw floating-point selections."""
import functools
import hashlib
import math
import operator
from pathlib import Path
import os
import struct
import subprocess
import sys

ROW = struct.Struct("<30Q")
MASK32 = (1 << 32) - 1


def input_at(lane, variant):
    x = (0x9e3779b9 * (lane + 1) ^ (variant * 0x85ebca6b)) & MASK32
    if variant == 0:
        x = 0x7fffffff
    elif variant == 1:
        x = 0x80000000 | lane
    return x, (x << 32) | (x ^ 0xeb12ca51)


def integer(values, width, signed):
    wrap = (1 << width) - 1
    sign = 1 << (width - 1)

    def numeric(x):
        return x - (1 << width) if signed and x & sign else x

    return (sum(values) & wrap, min(values, key=numeric), max(values, key=numeric),
            *(functools.reduce(op, values) for op in (operator.and_, operator.or_, operator.xor)))


def fp_values(lanes, variant, width):
    word, real = ("I", "f") if width == 32 else ("Q", "d")

    def bits(value):
        return struct.unpack("<" + word, struct.pack("<" + real, value))[0]

    values = [bits(float(t - 16)) for t in lanes]
    if variant < 2:
        values = [(1 << (width - 1)) if variant == 0 or t % 2 else 0 for t in lanes]
    elif variant == 2:
        values[len(lanes) // 2] = 0xffc12345 if width == 32 else 0xfff8000000004321

    def unpack(x):
        return struct.unpack("<" + real, struct.pack("<" + word, x))[0]

    def add(a, b):
        # The matrix uses at most one quiet NaN per group, signed zeros
        # and small exactly representable integers.
        x, y = unpack(a), unpack(b)
        if math.isnan(x) or math.isnan(y):
            if width == 32:
                return 0x7fffffff
            return a if math.isnan(x) else b
        return bits(x + y)

    return values, (add, lambda a, b: b if unpack(b) < unpack(a) else a,
                    lambda a, b: b if unpack(a) < unpack(b) else a)


def tree(values, op, sparse):
    n = len(values)
    if sparse and n != 32:
        stride = 1
        while stride < n:
            values = [op(x, values[i-stride]) if i >= stride else x for i, x in enumerate(values)]
            stride *= 2
        return [values[-1]] * n
    stride = n // 2
    while stride:
        values = [op(x, values[i ^ stride]) for i, x in enumerate(values)]
        stride //= 2
    return values


def expected_rows():
    for block in range(152):
        kind, variant = divmod(block, 4)
        width = 1 << kind if kind < 6 else 0
        groups = [list(range(start, start + width)) for start in range(0, 32, width)] if width else [
            [t for t in range(32) if (t * 13 + 7) % 32 < kind - 5]]
        warp = [(0,) * 30 for _ in range(32)]
        for lanes in groups:
            narrow, wide = zip(*(input_at(t, variant) for t in lanes))
            ints = tuple(n for values, w in ((narrow, 32), (wide, 64)) for signed in (False, True)
                         for n in integer(values, w, signed))
            floats = []
            for w in (32, 64):
                values, ops = fp_values(lanes, variant, w)
                floats.extend(tree(values, op, not width) for op in ops)
            for i, t in enumerate(lanes):
                warp[t] = ints + tuple(col[i] for col in floats)
        yield from warp


def verify(raw, expected):
    if len(raw) != len(expected) * ROW.size:
        raise ValueError(f"wrong length {len(raw)}")
    for i, (row, want) in enumerate(zip(ROW.iter_unpack(raw), expected)):
        if row != want:
            k = next(k for k in range(len(row)) if row[k] != want[k])
            raise ValueError(f"block {i//32}, lane {i%32}, field {k}: {row[k]:016x} != {want[k]:016x}")


def main(exe, capture):
    expected = tuple(expected_rows())
    golden = Path(capture).read_bytes()
    if hashlib.sha256(golden).hexdigest() != "b174594df68d3461ad66f160d1aaaeaf421a3533feaef1ff35f78466523abc97":
        raise ValueError("GB10 capture digest mismatch")
    verify(golden, expected)
    for order in ("ascending", "descending", "seeded:17"):
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        data = subprocess.check_output([exe], env=env, timeout=30)
        verify(data, expected)
        if data != golden:
            raise ValueError(f"{order}: raw comparison with GB10 failed")
        bad = bytearray(golden)
        bad[27 * 8 + 7] ^= 0x80  # Flip the sign of a negative zero.
        try:
            verify(bad, expected)
        except ValueError as exc:
            if not str(exc).startswith("block 0, lane 0, field 27:"):
                raise
        else:
            raise ValueError("missed signed-zero corruption")
        print(f"{order}: all {len(expected)*30:,} fields matched GB10 and the CPU oracle, signed-zero fault caught")


if __name__ == "__main__":
    main(*sys.argv[1:])
