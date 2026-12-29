"""The functions of calls.h again, with exact fractions and none of the headers. An answer is a word, or NAN where the only thing said is that it is a NaN.
What an FP64 NaN becomes is what a GB10 gave: its own bits, made quiet, of the operand that ORDER has first."""
import fractions, math
F = fractions.Fraction
NAN = "nan"
ORDER = {"add": (1, 0), "sub": (1, 0), "mul": (1, 0), "div": (0, 1), "fma": (1, 2, 0), "sqrt": (0,), "rcp": (0,)}
FORMATS = {16: (5, 10), 32: (8, 23), 64: (11, 52)}


def value(w, bits):
    E, M = FORMATS[bits]; s, e, m = w >> bits - 1, w >> M & (1 << E) - 1, w & (1 << M) - 1
    if e == (1 << E) - 1: return NAN if m else (-math.inf if s else math.inf)
    return (-1) ** s * F(m + (1 << M if e else 0)) * F(2) ** (max(e, 1) - (1 << E - 1) + 1 - M)


def whole(q, mode):
    """The integer next to a fraction: nearest with ties to even, toward zero, up or down"""
    return round(q) if mode == "rn" else math.ceil(q) if mode == "ru" else math.floor(q) if mode == "rd" else math.trunc(q)


def word(q, bits, mode, zero=0):
    """The word of a fraction. zero: the sign of an exact zero"""
    E, M = FORMATS[bits]; low = 2 - (1 << E - 1); s = q < 0 or (q == 0 and zero); a = abs(q)
    if a == 0: return int(s) << bits - 1
    e = max(a.numerator.bit_length() - a.denominator.bit_length() - 1, low)
    while a >= F(2) ** (e + 1): e += 1
    n = abs(whole((-a if s else a) / F(2) ** (e - M), mode))
    if n == 2 << M: n, e = 1 << M, e + 1
    top = (1 << E) - 1 << M
    if e > (1 << E - 1) - 1:
        out = top if mode == "rn" or mode == ("rd" if s else "ru") else top - 1
    else: out = (e - low) * (1 << M) + n
    return int(s) << bits - 1 | out


def sign(w, bits): return w >> bits - 1


def plus(a, b, sa, sb, bits, mode):
    if NAN in (a, b): return NAN
    if math.inf in (abs(a), abs(b)):
        if abs(a) == abs(b) and a != b: return NAN
        t = a if abs(a) == math.inf else b
        return (t < 0) << bits - 1 | (1 << FORMATS[bits][0]) - 1 << FORMATS[bits][1]
    return word(a + b, bits, mode, (sa if sa == sb else mode == "rd") if a == b == 0 else mode == "rd")


def times(a, b):
    if NAN in (a, b): return NAN
    if math.inf in (abs(a), abs(b)): return NAN if 0 in (a, b) else math.inf if (a > 0) == (b > 0) else -math.inf
    return a * b


def end(q, s, bits, mode):
    if q == NAN: return NAN
    if abs(q) == math.inf: return (q < 0) << bits - 1 | (1 << FORMATS[bits][0]) - 1 << FORMATS[bits][1]
    return word(q, bits, mode, s)


def over(a, b, s, bits, mode):
    if NAN in (a, b) or a == b == 0 or abs(a) == abs(b) == math.inf: return NAN
    if b == 0 or abs(a) == math.inf: return end(-math.inf if s else math.inf, s, bits, mode)
    return word(F(0) if abs(b) == math.inf else a / b, bits, mode, s)


def root(q, bits, mode, inverse=False):
    """Of a positive fraction. Enough places that a sticky last one decides every rounding"""
    if inverse: q = 1 / q
    k = 200 + 2 * q.denominator.bit_length(); n = (q.numerator << 2 * k) // q.denominator; r = math.isqrt(n)
    exact = r * r * q.denominator == q.numerator << 2 * k
    return word(F(2 * r + (not exact), 1 << k + 1), bits, mode)


def integer(q, size, s, mode, bits):
    if q == NAN: return 1 << 63 if size == 64 else 1 << 31 if bits == 64 else 0
    low, high = (-(1 << size - 1), (1 << size - 1) - 1) if s else (0, (1 << size) - 1)
    return (low if q == -math.inf else high if q == math.inf else min(max(whole(q, mode), low), high)) & (1 << size) - 1


def beside(name, s, d, p):
    """The conversions of FP16, the integer functions and those of bits, or None. A NaN of FP16 is 7fff, one of FP32 7fffffff"""
    n, high, bits64 = p & 0xFFFFFFFF, p >> 32, d[0] if p % 8 else d[0] | 0x7FF0000000000001  # word64 of calls.h
    if name == "HALF_OF_FLOAT_RN": q = value(s[0], 32); return 0x7FFF if q == NAN else end(q, sign(s[0], 32), 16, "rn")
    if name == "FLOAT_OF_HALF": q = value(p & 0xFFFF, 16); return 0x7FFFFFFF if q == NAN else end(q, sign(p & 0xFFFF, 16), 32, "rn")
    if name == "__popc": return bin(n).count("1")
    if name == "__clz": return 32 - n.bit_length()
    if name in ("__int_as_float", "__uint_as_float", "__float_as_int", "__float_as_uint"): return s[0]
    if name in ("__longlong_as_double", "__double_as_longlong"): return bits64
    if name == "__double2hiint": return bits64 >> 32
    if name == "__double2loint": return bits64 & 0xFFFFFFFF
    if name == "__hiloint2double": return s[3] << 32 | s[0]
    if name == "__saturatef": q = value(s[0], 32); return 0 if q == NAN or q <= 0 else 0x3F800000 if q >= 1 else s[0]
    if name == "__byte_perm": both = (n | s[3] << 32).to_bytes(8, "little"); return sum(both[high >> 4 * i & 7] << 8 * i for i in range(4))


def answer(name, given):
    s, d, p = given; other = beside(name, s, d, p)
    if other is not None: return other
    base, mode = name[2:].rsplit("_", 1); bits = 32 if base[0] == "f" and base != "fma" else 64; W = s if bits == 32 else d
    v = [value(w, bits) for w in W[:3]]; g = [sign(w, bits) for w in W[:3]]
    if "2" in base:
        a, b = base.split("2"); sizes = {"int": (32, True), "uint": (32, False), "ll": (64, True), "ull": (64, False)}
        if a in sizes:
            size, has = sizes[a]; n = p & (1 << size) - 1; n -= has and n >> size - 1 << size
            return word(F(n), 32 if b == "float" else 64, mode)
        x, sx = (value(s[0], 32), sign(s[0], 32)) if a == "float" else (value(d[0], 64), sign(d[0], 64))
        if b == "float" and x == NAN: return sx << 31 | 0x7FC00000 | d[0] % 2 ** 52 // 2 ** 29
        return end(x, sx, 32, mode) if b == "float" else integer(x, *sizes[b], mode, 32 if a == "float" else 64)
    op = {"fmaf": "fma", "fmaf_ieee": "fma", "fma": "fma"}.get(base, base[1:])
    if bits == 64:
        for i in ORDER[op]:
            if v[i] == NAN: return W[i] | 1 << 51
    if op == "add": return plus(v[0], v[1], g[0], g[1], bits, mode)
    if op == "sub": return plus(v[0], NAN if v[1] == NAN else -v[1], g[0], 1 - g[1], bits, mode)
    if op == "mul": return end(times(v[0], v[1]), g[0] ^ g[1], bits, mode)
    if op == "fma": return plus(times(v[0], v[1]), v[2], g[0] ^ g[1], g[2], bits, mode)
    if op == "div": return over(v[0], v[1], g[0] ^ g[1], bits, mode)
    if op == "rcp": return over(F(1), v[0], g[0], bits, mode)
    if v[0] == NAN or v[0] < 0: return NAN
    if op == "sqrt": return W[0] if v[0] in (0, math.inf) else root(v[0], bits, mode)
    if op == "rsqrt": return g[0] << 31 | 0x7F800000 if v[0] == 0 else 0 if v[0] == math.inf else root(v[0], bits, mode, True)
    raise KeyError(name)
