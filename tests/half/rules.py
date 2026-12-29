"""The functions of emu/half.h again, on Python's integers and with none of the header.
A number is (negative, m, u) for m * 2^u, exactly, or NAN, or (negative, INF)."""
NAN, INF = "nan", "inf"
QUIET = 0x7FFF  # the one FP16 NaN that comes out


def number(w, E, M):
    s, e, m = w >> E + M, w >> M & (1 << E) - 1, w & (1 << M) - 1
    if e == (1 << E) - 1: return NAN if m else (s, INF)
    return s, m + (1 << M if e else 0), max(e, 1) - (1 << E - 1) + 2 - M - 1


def cut(m, by, negative, mode):
    """m / 2^by as a whole number"""
    if by <= 0: return m << -by
    k, rest, half = m >> by, m & (1 << by) - 1, 1 << by - 1
    if mode == "rn": return k + (rest > half or rest == half and k & 1)
    return k + (rest > 0 and mode == ("rd" if negative else "ru"))


def fp16(x, mode="rn"):
    if x == NAN: return QUIET
    s = x[0] << 15
    if x[1] == INF: return s | 0x7C00
    _, m, u = x
    if not m: return s
    top = max(m.bit_length() - 1 + u, -14)
    if top > 40: m, u, top = 1, 40, 40
    code = (top + 14 << 10) + cut(m, top - 10 - u, x[0], mode)
    if code >= 0x7C00: code = 0x7C00 if mode in ("rn", "rd" if x[0] else "ru") else 0x7BFF
    return s | code


def plus(x, y):
    if NAN in (x, y): return NAN
    if INF in (x[1], y[1]): return NAN if x[1] == y[1] and x[0] != y[0] else x if x[1] == INF else y
    u = min(x[2], y[2]); n = sum((-m if s else m) << e - u for s, m, e in (x, y))
    return (x[0] & y[0] if n == 0 else int(n < 0)), abs(n), u


def times(x, y):
    if NAN in (x, y): return NAN
    s = x[0] ^ y[0]
    if INF in (x[1], y[1]): return NAN if 0 in (x[1], y[1]) else (s, INF)
    return s, x[1] * y[1], x[2] + y[2]


def minus(x): return x if x == NAN else (1 - x[0], *x[1:])
def h(w): return number(w, 5, 10)


def order(w):
    """Of FP16 words that are no NaN, in the order of the numbers, -0 below +0"""
    return -(w & 0x7FFF) - 1 if w >> 15 else w


def fraction_free(w, mode):
    x = h(w)
    if x == NAN or x[1] == INF: return fp16(x)
    return fp16((x[0], cut(x[1], -x[2], x[0], mode), 0) if x[2] < 0 else x)


def integer(w, size, signed, mode):
    x = h(w); low, high = (-(1 << size - 1), (1 << size - 1) - 1) if signed else (0, (1 << size) - 1)
    if x == NAN: return 1 << 63 if size == 64 else 0
    n = high + 1 if x[1] == INF else cut(x[1], -x[2], x[0], mode)
    return min(max(-n if x[0] else n, low), high) & (1 << size) - 1


def one(op, a, b, c):
    """The functions of a single number that have a pair's beside them"""
    if op in ("add", "add_rn"): return fp16(plus(h(a), h(b)))
    if op in ("sub", "sub_rn"): return fp16(plus(h(a), minus(h(b))))
    if op in ("mul", "mul_rn"): return fp16(times(h(a), h(b)))
    if op == "fma": return fp16(plus(times(h(a), h(b)), h(c)))
    if op.endswith("_sat"):
        w = one(op[:-4], a, b, c); return 0 if h(w) == NAN or w >> 15 else min(w, 0x3C00)
    if op == "fma_relu":
        w = one("fma", a, b, c); return w if h(w) == NAN or not w >> 15 else 0
    if op == "neg": return QUIET if h(a) == NAN else a ^ 0x8000
    if op == "abs": return QUIET if h(a) == NAN else a & 0x7FFF
    if op[:3] in ("max", "min"):
        real = [w for w in (a, b) if h(w) != NAN]
        if not real or op.endswith("_nan") and len(real) < 2: return QUIET
        return (max if op[:3] == "max" else min)(real, key=order)
    if op in ("trunc", "ceil", "floor", "rint"): return fraction_free(a, {"trunc": "rz", "ceil": "ru", "floor": "rd", "rint": "rn"}[op])
    raise KeyError(op)


COMPARE = {"eq": lambda o: o == 0, "ne": lambda o: o != 0, "le": lambda o: o <= 0, "ge": lambda o: o >= 0, "lt": lambda o: o < 0, "gt": lambda o: o > 0}


def true(op, a, b):
    if NAN in (h(a), h(b)): return op.endswith("u")
    a, b = (0 if w == 0x8000 else order(w) for w in (a, b))
    return COMPARE[op[:2]]((a > b) - (a < b))


SIZES = {"char": (8, 1), "uchar": (8, 0), "short": (16, 1), "ushort": (16, 0), "int": (32, 1), "uint": (32, 0), "ll": (64, 1), "ull": (64, 0)}


def f32(w):
    x = h(w)
    if x == NAN: return 0x7FFFFFFF
    if x[1] == INF: return x[0] << 31 | 0x7F800000
    n = x[1].bit_length()
    return x[0] << 31 | ((x[2] + n - 1 + 127 << 23) + (x[1] << 24 - n) - (1 << 23) if n else 0)


def answer(name, given):
    (a, a2, b, b2, c, c2, _, _), (s, t), d, p = given; pair = lambda lo, hi: hi << 16 | lo; f = lambda w, m="rn": fp16(number(w, 8, 23), m); n = name.strip("_")
    if n.startswith("half2") and n[5:].split("_")[0] in SIZES: to, mode = n[5:].split("_"); return integer(a, *SIZES[to], mode)
    if "2half_" in n and n.split("2")[0] in SIZES:
        size, signed = SIZES[n.split("2")[0]]; p &= (1 << size) - 1; p -= signed and p >> size - 1 << size
        return fp16((int(p < 0), abs(p), 0), n[-2:])
    if n.startswith("float2half2"): return pair(f(s), f(s))
    if n in ("floats2half2_rn", "float22half2_rn"): return pair(f(s), f(t))
    if n.startswith("float2half"): return f(s, n[11:] or "rn")
    if n == "double2half": return fp16(number(d, 11, 52))
    if n in ("half2float", "low2float"): return f32(a)
    if n == "high2float": return f32(a2)
    if n == "half22float2": return f32(a2) << 32 | f32(a)
    moved = {"make_half2": (a, b), "halves2half2": (a, b), "half2half2": (a, a), "low2half": (a, 0), "high2half": (a2, 0), "low2half2": (a, a), "high2half2": (a2, a2),
             "lows2half2": (a, b), "highs2half2": (a2, b2), "lowhigh2highlow": (a2, a), "half_as_short": (a, 0), "short_as_half": (p & 0xFFFF, 0)}
    if n in moved: return pair(*moved[n])
    if n == "hisnan": return int(h(a) == NAN)
    if n == "hisnan2": return pair(*(0x3C00 * (h(w) == NAN) for w in (a, a2)))
    if n == "hisinf": return {0x7C00: 1, 0xFC00: 0xFFFFFFFF}.get(a, 0)
    if n == "hcmadd":
        r, i = one("fma", a, b, c), one("fma", a, b2, c2)
        return pair(one("fma", one("neg", a2, 0, 0), b2, r), one("fma", a2, b, i))
    if n[:2] == "hb": return int(true(n[2:-1], a, b) and true(n[2:-1], a2, b2))
    if n[1:3] in COMPARE and n[3:].lstrip("u") in ("", "2", "2_mask"):
        if n.endswith("2_mask"): return pair(*(0xFFFF * true(n[1:-6], *w) for w in ((a, b), (a2, b2))))
        if n.endswith("2"): return pair(*(0x3C00 * true(n[1:-1], *w) for w in ((a, b), (a2, b2))))
        return int(true(n[1:], a, b))
    if n[:2] == "h2": return pair(one(n[2:], a, b, c), one(n[2:], a2, b2, c2))
    op = n[1:]
    if "2" in op: op = op.replace("2", ""); return pair(one(op, a, b, c), one(op, a2, b2, c2))
    return one(op, a, b, c)
