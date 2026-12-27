# SPDX-License-Identifier: Apache-2.0
"""Inputs and expected results of tests/k03_window_rows: one value after the other, no threads, no kernel code."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import inf, nan, nextafter, tanh
from operator import mul
import struct

N, K = 3072, 1536  # of both Sparkplug tests
G, TILES, STRIDE = K // 32, N // 16, K // 32 * 296
PARTS = 12  # column ranges of a tile, four groups each: the order of a row's sums
# name: (SpkEpilogue, bytes of a value). The Sparkplug tests leave the clamp at 0, and the launcher then takes 16.
EPILOGUES = {"f32": (4, 4), "bf16": (0, 2), "relu2": (1, 2), "add": (2, 2), "half": (5, 2)}
WINDOWS = {2: 2, 3: 3, 4: 4, "leak": 3}  # a window's rows


# --- numbers ------------------------------------------------------------------------------------------------------------------
def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bf16(x):
    """FP32 to the bits of BF16, ties to even."""
    b = bits(x)
    return b >> 16 | 0x40 if b << 1 & 0xFFFFFFFF > 0xFF000000 else b + 0x7FFF + (b >> 16 & 1) >> 16


def wide(b):
    return struct.unpack("<f", struct.pack("<I", b << 16))[0]


def fused(product, c):
    """product + c rounded once to FP32. The product is exact; the FP64 sum is rounded to odd, so the second rounding is right."""
    s = product + c
    back = s - product
    lost = (product - (s - back)) + (c - back)
    if lost and not struct.unpack("<Q", struct.pack("<d", s))[0] & 1:
        s = nextafter(s, inf if lost > 0 else -inf)
    return f32(s)


# --- the inputs of Sparkplug's tests/linear.rs, transcribed ----------------------------------------------------------------------
def noise(i):
    return f32(f32((i * 2654435761 % 2 ** 64 >> 7) % 20001 / 10000.0) - 1.0)


def activations(window):
    """The BF16 bits of each row."""
    if window == "leak":
        base = [noise(i + 31) for i in range(K)]
        rows = [[f32(v * f32(1.3e30)) for v in base], base[:], [f32(v * f32(7.9e-31)) for v in base]]
        rows[1][K // 2] = nan
        return [list(map(bf16, row)) for row in rows]
    return [[bf16(f32(noise(m * K + c + N + window) * (40.0 if (m * K + c) % 97 == 3 else 1.0))) for c in range(K)] for m in range(window)]


def addends(rows):
    return [[bf16(f32(noise(m * N + i + 99) * 3.0)) for i in range(N)] for m in range(rows)]


TRIED = [f32(s) for s in (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76)]


def quantize(w):
    """int4.rs, quantize_group: codes, zero point, BF16 scale."""
    low, high, best = min(0.0, *w), max(0.0, *w), None
    for shrink in TRIED:
        scale = bf16(max(f32(f32(f32(high - low) * shrink) / 15.0), 2.0 ** -126))
        s = wide(scale)
        zero = min(max(round(f32(f32(-low * shrink) / s)), 0), 15)
        codes = [min(max(round(f32(x / s)) + zero, 0), 15) for x in w]
        error = 0.0
        for x, code in zip(w, codes):
            d = f32(f32((code - zero) * s) - x)
            error = f32(error + f32(d * d))
        if best is None or error < best[0]:
            best = error, codes, zero, scale
    return best[1:]


def worked_examples():
    """The two worked examples of int4.rs."""
    codes, zero, scale = quantize([f32(i / 31.0) for i in range(32)])
    assert (scale, zero, codes[0], codes[31]) == (0x3D89, 0, 0, 15)
    codes, zero, scale = quantize([
        0.265625, -1.234375, 0.609375, -0.046875, -0.515625, 0.625, 1.0, -1.375, -0.15625, -1.15625, -0.125, 1.0, 1.1875, 1.03125, -0.984375, -0.765625,
        0.375, -0.390625, -0.328125, -0.34375, -0.046875, 1.453125, -2.03125, -0.15625, 0.15625, 0.9375, -0.609375, 0.578125, -0.40625, -0.8125, -1.421875, 1.03125])
    assert (scale, zero, codes) == (0x3E51, 9, [10, 3, 12, 9, 6, 12, 14, 2, 8, 3, 8, 14, 15, 14, 4, 5, 11, 7, 7, 7, 9, 15, 0, 8, 10, 14, 6, 12, 7, 5, 2, 14])


def packed(groups):
    """A tile of 16 rows, WEIGHT_FORMAT.md 6.2 and 6.3: codes in the order of the tensor core's operands, scales, zero points."""
    words, tail = [0] * (64 * G), bytearray(40 * G)
    for r, row in enumerate(groups):
        for g, (codes, zero, scale) in enumerate(row):
            for c, code in enumerate(codes, 32 * g):
                words[c // 16 * 32 + 4 * (r % 8) + c % 8 // 2] |= code << 4 * (c % 2 + 2 * (r // 8) + 4 * (c % 16 // 8))
            struct.pack_into("<H", tail, 32 * g + 2 * r, scale)
            tail[32 * G + 8 * g + r // 2] |= zero << r % 2 * 4
    return struct.pack(f"<{64 * G}I", *words) + tail


# --- the sums -----------------------------------------------------------------------------------------------------------------
class Row:
    """A row of activations as K03 describes it: per group of 32 columns a whole number of 2^(top - 156), and that as eight balanced
    digits of base 16, two of them a part."""

    def __init__(self, row):
        self.value, self.unit, self.parts, self.sum = list(map(wide, row)), [], [], []
        for g in range(G):
            group = row[32 * g:32 * g + 32]
            top = max(1, *(b >> 7 & 255 for b in group))
            pairs = []
            for b in group:
                e = b >> 7 & 255
                shift = top - max(e, 1)
                whole = ((b & 127 | (128 if e else 0)) << 22) + (1 << shift >> 1) >> shift
                rest, digits = -whole if b >> 15 else whole, []
                for _ in range(8):
                    digits.append((rest + 8) % 16 - 8)
                    rest = (rest - digits[-1]) // 16
                assert rest == 0
                pairs.append([digits[2 * t] + 16 * digits[2 * t + 1] for t in range(4)])
            self.unit.append([nan if top == 255 else 2.0 ** (top - 156 + 8 * t) for t in range(4)])
            self.sum.append([sum(p[t] for p in pairs) for t in range(4)])
            self.parts.append([sum(p[t] + 136 << 20 * t for t in range(4)) for p in pairs])  # four sums in one: none reaches 2^20


@lru_cache(1)
def rows():
    return {window: list(map(Row, activations(window))) for window in WINDOWS}


# What a faulty copy of the kernel takes for row m of a window: whose whole numbers, whose sum, whose unit, which row's scale, which order
RIGHT = lambda m: (m, m, m, 8, 1)
FAULTS = {
    "scale": lambda m: (m, m, m, 0, 1),
    "sum": lambda m: (m, 0, m, 8, 1),
    "unit": lambda m: (m, m, 1, 8, 1),
    "staged": lambda m: (m % 2, m, m, 8, 1),
    "order": lambda m: (m, m, m, 8, -1),
}


def total(tile, dots, xs, r, take):
    """Output r of the tile for one row: an FP32 sum per part and column range, in the order of the groups; then the parts, then the ranges."""
    whole, shift, unit, up, step = take
    if xs[unit].unit[G // 2][0] != xs[unit].unit[G // 2][0]:
        return nan
    value = 0.0
    for part in range(PARTS)[::step]:
        sums = [0.0] * 4
        for g in range(part * G // PARTS, (part + 1) * G // PARTS):
            zero, scale = tile[r][g][1], tile[r % 8 + up * (r // 8)][g][2]
            for t in range(4):
                sums[t] = fused(wide(scale) * (dots[whole][g][t] - zero * xs[shift].sum[g][t]) * xs[unit].unit[g][t], sums[t])
        a, b, c, d = sums
        value = f32(value + f32(f32(a + b) + f32(c + d)))
    return value


def one_tile(index):
    """The tile's bytes; {(window, fault or None): its 16 outputs for each row}; and FP64 references for the windows."""
    tile = []
    for r in range(16 * index, 16 * index + 16):
        spread = f32(1.0 + r % 7)
        w = [f32(f32(noise(r * K + c) * f32(0.05)) * spread) for c in range(K)]
        tile.append([quantize(w[32 * g:32 * g + 32]) for g in range(G)])
    out, reference = {}, {}
    for window, xs in rows().items():
        values = {}
        for r, row in enumerate(tile):
            dots = []
            for x in xs:
                line = []
                for g, (codes, _, _) in enumerate(row):
                    four, bias = sum(map(mul, codes, x.parts[g])), 136 * sum(codes)
                    line.append([(four >> 20 * t & 0xFFFFF) - bias for t in range(4)])
                dots.append(line)
            for fault, take in {None: RIGHT, **(FAULTS if window != 2 else {})}.items():
                for m in range(len(xs)):
                    values.setdefault((fault, m), []).append(total(tile, dots, xs, r, take(m)))
            exact = [(code - zero) * wide(scale) for codes, zero, scale in row for code in codes]
            for m, x in enumerate(xs):
                reference.setdefault((window, m), []).append(sum(map(mul, exact, x.value)))
        for (fault, m), sixteen in values.items():
            out.setdefault((window, fault), []).append(sixteen)
    return packed(tile), out, reference


# --- the epilogues ------------------------------------------------------------------------------------------------------------
def store(name, v, add):
    if name == "f32":
        return struct.pack("<f", v)
    if name == "half":
        return struct.pack("<e", v)  # rounds once, ties to even
    if name == "add":
        return struct.pack("<H", bf16(f32(v + wide(add))))
    if name == "bf16":
        return struct.pack("<H", bf16(v))
    c = f32(16.0 * tanh(wide(bf16(v)) / 16.0))
    # The last bits of a tanhf differ from one library to the next: no value may be so near the middle of two BF16 that it matters.
    assert abs((bits(c) & 0xFFFF) - 0x8000) > 4, v
    r = max(wide(bf16(c)), 0.0)
    return struct.pack("<H", bf16(f32(r * r)))


class Oracle:
    def __init__(self, processes=16):
        worked_examples()
        with ProcessPoolExecutor(processes) as pool:
            tiles, outs, references = zip(*pool.map(one_tile, range(TILES), chunksize=4))
        self.weight = b"".join(tiles)
        assert len(self.weight) == TILES * STRIDE
        self.x = {window: [struct.pack(f"<{K}H", *row) for row in activations(window)] for window in WINDOWS}
        self.addend = addends(4)
        self.add = [struct.pack(f"<{N}H", *row) for row in self.addend]
        self.values = {key: [[v for out in outs for v in out[key][m]] for m in range(WINDOWS[key[0]])] for key in outs[0]}
        # The FP32 sums against FP64 ones of the same matrix, with the Sparkplug test's bound
        self.worst = 0.0
        for window, count in WINDOWS.items():
            for m in range(count):
                if (window, m) != ("leak", 1):
                    want = [v for part in references for v in part[window, m]]
                    got = self.values[window, None][m]
                    self.worst = max(self.worst, (sum((a - b) ** 2 for a, b in zip(got, want)) / sum(b * b for b in want)) ** 0.5)
        assert self.worst <= 1e-5

    def y(self, window, epilogue, fault=None):
        """The stored bytes of each row of the window."""
        return [b"".join(store(epilogue, v, a) for v, a in zip(row, self.addend[m])) for m, row in enumerate(self.values[window, fault])]
