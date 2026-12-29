"""The rules of README.md once more, on Python's whole numbers: one element of D at a time, from the registers of a warp.

It shares nothing with emu/mma_sync.cpp. A Rule with other numbers is a wrong rule, for the controls of check.py."""
import struct
from dataclasses import dataclass

BITS = {"f64": 64, "f32": 32, "tf32": 32, "s32": 32, "f16": 16, "bf16": 16, "u4": 4, "s4": 4, "b1": 1}
FORMAT = {"f32": (8, 23), "f16": (5, 10), "bf16": (8, 7), "tf32": (8, 10), "e4m3": (4, 3), "e5m2": (5, 2), "e3m2": (3, 2), "e2m3": (2, 3), "e2m1": (2, 1), "f64": (11, 52)}


@dataclass
class Rule:
    cut: int = 25  # bits kept below the largest exponent
    least: int = -133  # and the least that this exponent counts as
    cut4: int = 35  # the same for sums of 16 products of 4 bits
    least4: int = -139
    group: int = 16
    zeros: bool = False  # a product of 0 counts for the largest exponent
    cancelled: bool = True  # a sum of 0 counts, if a product in it is not 0
    normalized: bool = False  # 1.5 * 1.5 has exponent 1
    nearest: bool = False  # an FP32 D is rounded to nearest even
    toward_zero: bool = False  # and an FP16 D cut off
    backward: bool = False  # f64: from the last product to the first


class Name:
    def __init__(self, text):
        parts = text.split(".")
        shape = next(p for p in parts if p[0] == "m" and p[1].isdigit())
        self.m, rest = shape[1:].split("n")
        self.n, self.k = map(int, rest.split("k"))
        self.m = int(self.m)
        self.d, self.a, self.b, self.c = [p for p in parts if p in FORMAT or p in BITS or p in ("u8", "s8")][:4]
        self.sp = "sp" in parts
        self.sparse = self.sp or "sp::ordered_metadata" in parts
        self.packed = "kind::mxf4" in parts or "kind::mxf4nvf4" in parts
        self.scale = next((p for p in ("ue8m0", "ue4m3") if p in parts), None)
        self.scales = next((int(p[11]) for p in parts if p.startswith("scale_vec")), 0)
        self.parts = parts
        self.used = self.k // 2 if self.sparse else self.k

    def bits(self, t):
        return 4 if self.packed and t == "e2m1" else BITS.get(t, 8)


def decode(t, code):
    """(None, m, q) for the number m * 2^q, or ("nan" or "inf", sign, 0)."""
    e, m = FORMAT[t]
    sign, field, low = code >> (e + m) & 1, code >> m & (1 << e) - 1, code & (1 << m) - 1
    if field == (1 << e) - 1 and t not in ("e3m2", "e2m3", "e2m1") and (t != "e4m3" or low == 7):
        return ("nan" if low else "inf", -1 if sign else 1, 0)
    value = low | (1 << m if field else 0)
    return (None, -value if sign else value, max(field, 1) - (1 << e - 1) + 1 - m)


def pack(magnitude, q, negative, t, up):
    """magnitude * 2^q in the type, of which `up` says how it is rounded: to nearest even, or cut off."""
    e, m = FORMAT[t]
    least = 2 - (1 << e - 1) - m
    last = max(q + magnitude.bit_length() - 1 - m, least)
    kept = magnitude << q - last if q >= last else magnitude >> last - q
    if q < last and up:
        rest, half = magnitude - (kept << last - q), 1 << last - q - 1
        kept += rest > half or (rest == half and kept & 1)
    code = kept + (last - least << m)
    top = (1 << e) - 1 << m
    if kept == 0:
        return 0
    return (min(code, top) if code < top or up or last - least >= (1 << e) - 2 else top) | (negative << e + m)


def aligned_sum(terms, exponents, cut, least):
    """terms: (m, q). What each has below 2^(top - cut) goes, and the rest is added. The sum and its unit."""
    if not exponents:
        return 0, 0
    unit = max(max(exponents), least) - cut
    total = 0
    for m, q in terms:
        kept = abs(m) << q - unit if q >= unit else abs(m) >> unit - q
        total += kept if m > 0 else -kept
    return total, unit


class Warp:
    """The operands of one case, as matrices."""

    def __init__(self, name, selector, raw):
        f = self.f = name
        lanes = [struct.unpack_from("<16I8I8I3I4B", raw, 144 * i) for i in range(32)]
        a, b, c = [x[0:16] for x in lanes], [x[16:24] for x in lanes], [x[24:32] for x in lanes]
        metadata, scale_a, scale_b, pick = [x[32] for x in lanes], [x[33] for x in lanes], [x[34] for x in lanes], lanes[0][35:39]

        def element(words, i, bits):
            return words[2 * i] | words[2 * i + 1] << 32 if bits == 64 else words[i * bits // 32] >> i * bits % 32 & (1 << bits) - 1

        wa, wb, wc = f.bits(f.a), f.bits(f.b), f.bits(f.c)
        if f.m == 8 and f.k == 4 and f.a == "f16":
            self.quads = [[(element(a[l], i, 16), element(b[l], i, 16)) for i in range(4)] + [[element(c[l], i, wc) for i in range(8)]] for l in range(32)]
            return
        tall, unit = f.m == 16, max(wa, 32)
        ea, eb = unit // wa, unit // wb
        self.a = [[0] * f.used for _ in range(f.m)]
        self.b = [[0] * f.k for _ in range(f.n)]
        self.c = [[0] * f.n for _ in range(f.m)]
        for l in range(32):
            g, t = divmod(l, 4)
            for i in range(f.m * f.used * wa // 32 // wa):
                r, j = divmod(i, ea)
                row, step = (g + 8 * (r % 2), r // 2) if tall else (g, r)
                self.a[row][ea * (4 * step + t) + j] = element(a[l], i, wa)
            for i in range(f.n * f.k // 32):
                r, j = divmod(i, eb)
                self.b[g][eb * (4 * r + t) + j] = element(b[l], i, wb)
            for i in range(f.m // 4):
                self.c[g + 8 * (i // 2)][2 * t + i % 2] = element(c[l], i, wc)
        self.at = [list(range(f.k)) for _ in range(f.m)]
        if f.sparse:
            self.at = [self.columns(metadata, selector, row) for row in range(16)]
        if f.scales:
            self.sa = [[scale_a[4 * (row % 8) + 2 * pick[1] + row // 8] >> 8 * (pick[0] + i) & 255 for i in range(f.scales)] for row in range(16)]
            self.sb = [[scale_b[4 * column + pick[3]] >> 8 * (pick[2] + i) & 255 for i in range(f.scales)] for column in range(8)]

    def columns(self, metadata, selector, row):
        f = self.f
        bits = f.bits(f.a)
        if bits >= 16:  # the metadata of rows g and g + 8 are the halves of a word
            per_lane, first = (8 if bits == 16 else 4), 4 * (row % 8)
            lanes = [first + selector] if f.used == per_lane else [first + 2 * selector, first + 2 * selector + 1]
            nibbles = [metadata[l] >> 16 * (row // 8) + 4 * i & 15 for l in lanes for i in range(4)]
        else:
            first = 4 * (row % 8) + row // 8 + 2 * selector
            count = f.used // (4 if bits == 4 else 2)
            nibbles = [metadata[first + 2 * (i // 8)] >> 4 * (i % 8) & 15 for i in range(count)]
        out = []
        for i, x in enumerate(nibbles):
            if bits == 32:
                out.append(2 * i + {4: 0, 14: 1}[x])
                continue
            low, high = x & 3, x >> 2
            if low > high and not (f.a in ("f16", "u8", "s8", "u4", "s4")):
                low, high = min(low, 2), max(high, 1)  # the instruction as it is: not in order
            out += [8 * i + 2 * low, 8 * i + 2 * low + 1, 8 * i + 2 * high, 8 * i + 2 * high + 1] if bits == 4 else [4 * i + low, 4 * i + high]
        return out

    def results(self, rule):
        """D, as the registers of the lanes one after the other."""
        f = self.f
        if hasattr(self, "quads"):
            return self.four(rule)
        d = [[self.element(rule, row, column) for column in range(f.n)] for row in range(f.m)]
        out, size = [], f.bits(f.d)
        for l in range(32):
            codes = [d[l // 4 + 8 * (i // 2)][2 * (l % 4) + i % 2] for i in range(f.m // 4)]
            out.append(b"".join(struct.pack({64: "<Q", 32: "<I", 16: "<H"}[size], x) for x in codes))
        return b"".join(out)

    def element(self, rule, row, column):
        f = self.f
        xs, ys, c = self.a[row], [self.b[column][k] for k in self.at[row]], self.c[row][column]
        if f.d == "s32":
            return self.whole(xs, ys, c)
        if f.a == "f64":
            return self.double(rule, xs, ys, c)
        if f.a == "e2m1" and not f.packed:
            xs = [x & 63 for x in xs]  # as e2m3: the two bits below the element are more of its mantissa
        if f.b == "e2m1" and not f.packed:
            ys = [y & 63 for y in ys]
        ta, tb = ["e2m3" if t == "e2m1" and not f.packed else t for t in (f.a, f.b)]
        if ta == "tf32":
            xs, ys = [x >> 13 for x in xs], [y >> 13 for y in ys]
        x, y, z = [decode(ta, v) for v in xs], [decode(tb, v) for v in ys], decode(f.c, c)
        half = f.d == "f16"
        nan, inf = 0x7FFF if half else 0x7FFFFFFF, 0x7C00 if half else 0x7F800000
        scales = [(self.scale(self.sa[row][i]), self.scale(self.sb[column][i])) for i in range(f.scales)]
        signs = set() if z[0] is None else {z[1]} if z[0] == "inf" else {1, -1}
        if any(s is None for pair in scales for s in pair):
            signs = {1, -1}
        for p, q in zip(x, y):
            if p[0] or q[0]:
                signs |= {1, -1} if "nan" in (p[0], q[0]) or not p[1] or not q[1] else {1 if (p[1] < 0) == (q[1] < 0) else -1}
        if signs:
            return nan if len(signs) == 2 else inf | (0x8000 if half else 0x80000000) * (signs == {-1})

        fa, fb, fc = FORMAT[ta][1], FORMAT[tb][1], FORMAT[f.c][1]
        terms, exponents = [], []
        if z[1]:
            terms.append((z[1], z[2]))
            exponents.append(z[2] + fc)
        if f.packed:
            for g in range(0, 64, rule.group):
                part = g * f.scales // 64
                (sm, se), (tm, te) = scales[part]
                whole = [x[i][1] * y[i][1] << x[i][2] + y[i][2] + 2 for i in range(g, g + rule.group)]  # in quarters
                total, point = sum(whole) * sm * tm, 6 if f.scale == "ue4m3" else 0
                terms.append((total, se + te - 2 - point))
                if rule.zeros or total or (rule.cancelled and any(whole) and sm and tm):
                    exponents.append(se + te)
            total, unit = aligned_sum(terms, exponents, rule.cut4, rule.least4)
        else:
            scale = scales[0][0][1] + scales[0][1][1] if scales else 0
            for p, q in zip(x, y):
                m, e = p[1] * q[1], p[2] + q[2] + scale
                terms.append((m, e))
                if m or rule.zeros:
                    exponents.append(e + fa + fb + (rule.normalized and abs(m).bit_length() > fa + fb + 1))
            total, unit = aligned_sum(terms, exponents, rule.cut, rule.least)
        return pack(abs(total), unit, int(total < 0), f.d, not rule.toward_zero if half else rule.nearest)

    def scale(self, code):
        """(mantissa, exponent), or None for a NaN."""
        if self.f.scale == "ue8m0":
            return None if code == 255 else (1, code - 127)
        kind, m, q = decode("e4m3", code & 127)
        return None if kind else (m, q + 3)

    def whole(self, xs, ys, c):
        f = self.f
        c -= (c >> 31) << 32
        if f.a == "b1":
            total = c + sum((x ^ y if "xor" in f.parts else x & y) for x, y in zip(xs, ys))
        else:
            size = {"s8": 8, "s4": 4}
            signed = lambda t, v: v - (v >> size[t] - 1 << size[t]) if t in size else v
            total = c + sum(signed(f.a, x) * signed(f.b, y) for x, y in zip(xs, ys))
        if "satfinite" in f.parts:
            total = min(max(total, -(1 << 31)), (1 << 31) - 1)
        return total & 0xFFFFFFFF

    def double(self, rule, xs, ys, c):
        pairs = list(zip(xs, ys))
        for x, y in reversed(pairs) if rule.backward else pairs:
            c = fused("f64", x, y, c, next((p for p in self.f.parts if p in ("rn", "rz", "rm", "rp")), "rn"))
        return c

    def four(self, rule):
        f, words = self.f, []
        rows, cols = "row" == f.parts[4], "col" == f.parts[5]
        for l in range(32):
            t, high, base = l % 4, l // 16, l % 16 // 4 * 4
            quad = lambda up, i: self.quads[16 * up + base + i]
            for i in range(8):
                row, column = (t + 4 * high, i) if f.d == "f16" else ((t & 1) + (i & 2) + 4 * high, (i & 4) + (t & 2) + (i & 1))
                x = [quad(row // 4, row % 4)[k][0] if rows else quad(row // 4, k)[row % 4][0] for k in range(4)]
                y = [quad(column // 4, column % 4)[k][1] if cols else quad(column // 4, k)[column % 4][1] for k in range(4)]
                x, y = [widen(v) for v in x], [widen(v) for v in y]
                if f.c == "f16":
                    c = widen(quad(row // 4, row % 4)[4][column])
                else:
                    lane, at = (row & 1) + (column & 2), (row & 2) + (column & 4) + (column & 1)
                    c = quad(row // 4, lane)[4][at]
                one, zero = 0x3F800000, 0
                if f.d == "f16":
                    low = fused("f32", x[1], y[1], fused("f32", x[0], y[0], 0x80000000))
                    up = fused("f32", x[3], y[3], fused("f32", x[2], y[2], 0x80000000))
                    s = fused("f32", one, up, fused("f32", one, low, c))
                    kind, m, q = decode("f32", s)
                    words.append(struct.pack("<H", 0x7FFF if kind == "nan" else 0x7C00 | (m < 0) << 15 if kind else pack(abs(m), q, 0, "f16", True) | (s >> 31) << 15))
                else:
                    s = zero
                    for k in range(4):
                        s = fused("f32", x[k], y[k], s)
                    words.append(struct.pack("<I", fused("f32", one, s, c)))
        return b"".join(words)


def widen(code):
    kind, m, q = decode("f16", code)
    sign = code >> 15 << 31
    return 0x7FFFFFFF if kind == "nan" else sign | 0x7F800000 if kind else sign | pack(abs(m), q, 0, "f32", True)


def fused(t, a, b, c, mode="rn"):
    """a * b + c rounded once. An FP64 NaN is that of b, then of c, then of a, made quiet; FP32 has one."""
    e, m = FORMAT[t]
    x, y, z = (decode(t, v) for v in (a, b, c))
    sign_bit, inf = 1 << e + m, (1 << e) - 1 << m
    for v, raw in ((y, b), (z, c), (x, a)):
        if v[0] == "nan":
            return raw | 1 << m - 1 if t == "f64" else 0x7FFFFFFF
    invalid = 0xFFF8000000000000 if t == "f64" else 0x7FFFFFFF
    negative = (a ^ b) >> e + m & 1
    if x[0] or y[0]:
        if (not x[0] and not x[1]) or (not y[0] and not y[1]) or (z[0] and (c >> e + m) != negative):
            return invalid
        return inf | negative * sign_bit
    if z[0]:
        return c
    unit = min(x[2] + y[2], z[2])
    total = (x[1] * y[1] << x[2] + y[2] - unit) + (z[1] << z[2] - unit)
    if total == 0:
        both = not (x[1] and y[1]) and not z[1]
        minus = negative if both and negative == c >> e + m else mode == "rm"
        return minus * sign_bit
    minus, magnitude = int(total < 0), abs(total)
    if mode == "rn":
        return pack(magnitude, unit, 0, t, True) | minus * sign_bit
    least = 2 - (1 << e - 1) - m
    last = max(unit + magnitude.bit_length() - 1 - m, least)
    kept = magnitude << unit - last if unit >= last else magnitude >> last - unit
    away = mode == ("rm" if minus else "rp")
    kept += away and unit < last and kept << last - unit != magnitude
    code = kept + (last - least << m)
    if last - least >= (1 << e) - 2 or code >= inf:
        code = inf if away else inf - 1
    return code | minus * sign_bit
