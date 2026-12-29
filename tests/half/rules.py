"""The functions of emu/half.h, and of emu/include/cuda_bf16.h, again, on Python's integers and with none of the header.
A number is (negative, m, u) for m * 2^u, exactly, or NAN, or (negative, INF)."""
import functools
from decimal import Decimal, getcontext
NAN, INF = "nan", "inf"
getcontext().prec = 110  # sin and cos of numbers up to 2^128
QUIET = 0x7FFF  # the NaN that comes out, of both types. Conversions from FP64, and from BF16 to FP32, keep bits instead: nan64() and f32(), as a GB10 does
E, M = 5, 10     # of FP16. bf16() makes it BF16


def bf16():
    global E, M
    E, M = 8, 7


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


def pack(x, mode="rn"):
    if x == NAN: return QUIET
    s = x[0] << 15
    end, low = (1 << E) - 1 << M, 2 - (1 << E - 1)
    if x[1] == INF: return s | end
    _, m, u = x
    if not m: return s
    top = max(m.bit_length() - 1 + u, low)
    code = (top - low << M) + cut(m, top - M - u, x[0], mode)
    if code >= end: code = end if mode in ("rn", "rd" if x[0] else "ru") else end - 1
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
def h(w): return number(w, E, M)
def unity(): return (1 << E - 1) - 1 << M


def over(x, y):
    if NAN in (x, y): return NAN
    s = x[0] ^ y[0]
    if x[1] in (0, INF) or y[1] in (0, INF):
        if x[1] == y[1]: return NAN
        return (s, INF) if x[1] == INF or y[1] == 0 else (s, 0, 0)
    k, rest = divmod(x[1] << 60, y[1])  # what is behind the last bit only has to be there
    return s, 2 * k + (rest > 0), x[2] - y[2] - 61


def of(v):
    """A decimal as (negative, m, u), to more bits than any of these answers needs"""
    if not v: return 0, 0, 0
    n, d = abs(v).as_integer_ratio(); by = 200 - n.bit_length() + d.bit_length()
    k, rest = divmod(n << max(by, 0), d << max(-by, 0))
    return int(v < 0), 2 * k + (rest > 0), -by - 1


@functools.cache
def pi():
    def arctan(k):  # of 1 / k
        total = term = Decimal(1) / k; n = 1
        while abs(term) > Decimal(10) ** -108: term /= -k * k; n += 2; total += term / n
        return total
    return 4 * (4 * arctan(5) - arctan(239))


def sine(v, turn):
    """sin(v + turn quarter turns), by its series"""
    v = (v + turn * pi() / 2) % (2 * pi()); total = term = v; n = 1
    while abs(term) > Decimal(10) ** -60: term *= -v * v / ((n + 1) * (n + 2)); n += 2; total += term
    return total


@functools.cache
def curve(op, x):
    """Functions with no exact answer, but for a few numbers. x = h(w)"""
    if x == NAN: return QUIET
    s, m, u = x if x[1] != INF else (x[0], INF, 0)
    if op in ("sqrt", "rsqrt"):
        if not m: return pack(x if op == "sqrt" else (s, INF))
        if s: return QUIET
        if m == INF: return pack(x if op == "sqrt" else (0, 0, 0))
    if op[:3] == "log":
        if not m: return pack((1, INF))
        if s: return QUIET
        if m == INF: return pack(x)
    if op in ("sin", "cos") and m == INF: return QUIET
    if op == "tanh" and m == INF: return pack((s, 1, 0))
    if op in ("sin", "tanh") and not m: return pack(x)
    if op[:3] == "exp" and (m == INF or m.bit_length() + u > 9): return pack((0, 0, 0) if s else (0, INF))
    v = Decimal(m) * (Decimal(2) ** u) * (-1) ** s
    if op == "tanh": return pack((s, 1, 0)) if abs(v) > 30 else pack(of(v - v ** 3 / 3 + 2 * v ** 5 / 15 - 17 * v ** 7 / 315) if abs(v) < Decimal("1e-12") else of(1 - 2 / ((2 * v).exp() + 1)))
    f = {"sqrt": lambda: v.sqrt(), "rsqrt": lambda: 1 / v.sqrt(), "log": lambda: v.ln(), "log2": lambda: v.ln() / Decimal(2).ln(), "log10": lambda: v.log10(),
         "exp": lambda: v.exp(), "exp2": lambda: Decimal(2) ** v, "exp10": lambda: Decimal(10) ** v, "sin": lambda: sine(v, 0), "cos": lambda: sine(v, 1)}[op]
    return pack(of(f()))


def order(w):
    """Of words that are no NaN, in the order of the numbers, -0 below +0"""
    return -(w & 0x7FFF) - 1 if w >> 15 else w


def fraction_free(w, mode):
    x = h(w)
    if x == NAN or x[1] == INF: return pack(x)
    return pack((x[0], cut(x[1], -x[2], x[0], mode), 0) if x[2] < 0 else x)


def integer(w, size, signed, mode):
    x = h(w); low, high = (-(1 << size - 1), (1 << size - 1) - 1) if signed else (0, (1 << size) - 1)
    if x == NAN: return 1 << 63 if size == 64 else 0
    n = high + 1 if x[1] == INF else cut(x[1], -x[2], x[0], mode)
    return min(max(-n if x[0] else n, low), high) & (1 << size) - 1


def one(op, a, b, c):
    """The functions of a single number that have a pair's beside them"""
    if op in ("add", "add_rn"): return pack(plus(h(a), h(b)))
    if op in ("sub", "sub_rn"): return pack(plus(h(a), minus(h(b))))
    if op in ("mul", "mul_rn"): return pack(times(h(a), h(b)))
    if op == "div": return pack(over(h(a), h(b)))
    if op == "rcp": return pack(over((0, 1, 0), h(a)))
    if op == "fma": return pack(plus(times(h(a), h(b)), h(c)))
    if op.endswith("_sat"):
        w = one(op[:-4], a, b, c); return 0 if h(w) == NAN or w >> 15 else min(w, unity())
    if op == "fma_relu":
        w = one("fma", a, b, c); return w if h(w) == NAN or not w >> 15 else 0
    if op == "neg": return QUIET if h(a) == NAN else a ^ 0x8000
    if op == "abs": return QUIET if h(a) == NAN else a & 0x7FFF
    if op[:3] in ("max", "min"):
        real = [w for w in (a, b) if h(w) != NAN]
        if not real or op.endswith("_nan") and len(real) < 2: return QUIET
        return (max if op[:3] == "max" else min)(real, key=order)
    if op in ("trunc", "ceil", "floor", "rint"): return fraction_free(a, {"trunc": "rz", "ceil": "ru", "floor": "rd", "rint": "rn"}[op])
    return curve(op, h(a))


COMPARE = {"eq": lambda o: o == 0, "ne": lambda o: o != 0, "le": lambda o: o <= 0, "ge": lambda o: o >= 0, "lt": lambda o: o < 0, "gt": lambda o: o > 0}


def true(op, a, b):
    if NAN in (h(a), h(b)): return op.endswith("u")
    a, b = (0 if w == 0x8000 else order(w) for w in (a, b))
    return COMPARE[op[:2]]((a > b) - (a < b))


SIZES = {"char": (8, 1), "uchar": (8, 0), "short": (16, 1), "ushort": (16, 0), "int": (32, 1), "uint": (32, 0), "ll": (64, 1), "ull": (64, 0)}


def f32(w):
    """Exact: FP32 has every number of both types"""
    x = h(w)
    if x == NAN: return w << 16 if M == 7 else 0x7FFFFFFF
    if x[1] == INF: return x[0] << 31 | 0x7F800000
    top = max(x[1].bit_length() - 1 + x[2], -126); by = x[2] - top + 23
    return x[0] << 31 | ((top + 126 << 23) + (x[1] << by if by >= 0 else x[1] >> -by) if x[1] else 0)


def nan64(w):
    """The sign and the first M bits of the fraction, made quiet"""
    return w >> 63 << 15 | (1 << E + 1) - 1 << M - 1 | w >> 52 - M & (1 << M) - 1


def answer(name, given):
    (a, a2, b, b2, c, c2, _, _), (s, t), d, p = given; pair = lambda lo, hi: hi << 16 | lo; f = lambda w, m="rn": pack(number(w, 8, 23), m); n = name.strip("_").replace("bfloat16", "half")
    if n.startswith("half2") and n[5:].split("_")[0] in SIZES: to, mode = n[5:].split("_"); return integer(a, *SIZES[to], mode)
    if "2half_" in n and n.split("2")[0] in SIZES:
        size, signed = SIZES[n.split("2")[0]]; p &= (1 << size) - 1; p -= signed and p >> size - 1 << size
        return pack((int(p < 0), abs(p), 0), n[-2:])
    if n.startswith("float2half2"): return pair(f(s), f(s))
    if n in ("floats2half2_rn", "float22half2_rn"): return pair(f(s), f(t))
    if n.startswith("float2half"): return f(s, n[11:] or "rn")
    if n == "double2half": return nan64(d) if number(d, 11, 52) == NAN else pack(number(d, 11, 52))
    if n in ("half2float", "low2float"): return f32(a)
    if n == "high2float": return f32(a2)
    if n == "half22float2": return f32(a2) << 32 | f32(a)
    moved = {"make_half2": (a, b), "halves2half2": (a, b), "half2half2": (a, a), "low2half": (a, 0), "high2half": (a2, 0), "low2half2": (a, a), "high2half2": (a2, a2),
             "lows2half2": (a, b), "highs2half2": (a2, b2), "lowhigh2highlow": (a2, a), "half_as_short": (a, 0), "half_as_ushort": (a, 0), "short_as_half": (p & 0xFFFF, 0), "ushort_as_half": (p & 0xFFFF, 0)}
    if n in moved: return pair(*moved[n])
    if n == "hisnan": return int(h(a) == NAN)
    if n == "hisnan2": return pair(*(unity() * (h(w) == NAN) for w in (a, a2)))
    if n == "hisinf": return 0 if h(a) == NAN or h(a)[1] != INF else 0xFFFFFFFF if a >> 15 else 1
    if n == "hcmadd":
        r, i = one("fma", a, b, c), one("fma", a, b2, c2)
        return pair(one("fma", one("neg", a2, 0, 0), b2, r), one("fma", a2, b, i))
    if n[:2] == "hb": return int(true(n[2:-1], a, b) and true(n[2:-1], a2, b2))
    if n[1:3] in COMPARE and n[3:].lstrip("u") in ("", "2", "2_mask"):
        if n.endswith("2_mask"): return pair(*(0xFFFF * true(n[1:-6], *w) for w in ((a, b), (a2, b2))))
        if n.endswith("2"): return pair(*(unity() * true(n[1:-1], *w) for w in ((a, b), (a2, b2))))
        return int(true(n[1:], a, b))
    if n[:2] == "h2": return pair(one(n[2:], a, b, c), one(n[2:], a2, b2, c2))
    op = n[1:]
    if "2" in op and op not in ("log2", "exp2"): op = op.replace("2", ""); return pair(one(op, a, b, c), one(op, a2, b2, c2))
    return one(op, a, b, c)
