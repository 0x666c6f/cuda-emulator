"""Exact reference (Fractions only, no floating point).

ptx_bf16_fma(): the operation a spelling names, d = a*b + c exactly, rounded once to BF16 in the named mode
(PTX defines only .rn for half-precision fma; .rz/.rm/.rp are invalid PTX, used here only as the reference of what the spelling names).
.relu: negative results become +0, NaN results become the canonical NaN.
All arithmetic uses Fractions; no floating point.
"""
from fractions import Fraction

FMT = {'bf16': (8, 7), 'f16': (5, 10), 'f32': (8, 23)}
CANON = {'bf16': 0x7fff, 'f16': 0x7fff, 'f32': 0x7fffffff}


def decode(w, fmt):
    """-> ('nan', None) | ('inf', sign) | (Fraction, sign)"""
    e_bits, m_bits = FMT[fmt]
    sign = (w >> (e_bits + m_bits)) & 1
    e = (w >> m_bits) & ((1 << e_bits) - 1)
    m = w & ((1 << m_bits) - 1)
    bias = (1 << (e_bits - 1)) - 1
    if e == (1 << e_bits) - 1:
        return ('nan', None) if m else ('inf', sign)
    v = Fraction(m, 1 << m_bits) * Fraction(2) ** (1 - bias) if e == 0 else \
        Fraction((1 << m_bits) + m, 1 << m_bits) * Fraction(2) ** (e - bias)
    return (-v if sign else v), sign


def encode(v, sign, fmt, mode):
    """Round exact Fraction v (sign used only when v == 0) to fmt in mode (rn, rz, rm, rp)."""
    e_bits, m_bits = FMT[fmt]
    bias = (1 << (e_bits - 1)) - 1
    top = 1 << (e_bits + m_bits)
    inf_w = ((1 << e_bits) - 1) << m_bits
    max_w = inf_w - 1
    if v == 0:
        return top if sign else 0
    neg = v < 0
    a = -v if neg else v
    s = top if neg else 0
    quantum_e = 1 - bias - m_bits  # exponent of the smallest subnormal
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    e = max(e, 1 - bias)
    q = a / Fraction(2) ** (e - m_bits)  # significand in units of the last place
    n, r = divmod(q.numerator, q.denominator)
    rest = Fraction(r, q.denominator)
    if mode == 'rn':
        up = rest > Fraction(1, 2) or (rest == Fraction(1, 2) and n & 1)
    elif mode == 'rz':
        up = False
    elif mode == 'rm':
        up = neg and rest > 0
    elif mode == 'rp':
        up = (not neg) and rest > 0
    else:
        raise ValueError(mode)
    n += up
    # rebuild the word from (n, e)
    if n >= (2 << m_bits):
        n >>= 1
        e += 1
    if e > (1 << e_bits) - 2 - bias:  # overflow
        to_inf = mode == 'rn' or (mode == 'rp' and not neg) or (mode == 'rm' and neg)
        return s | (inf_w if to_inf else max_w)
    if n < (1 << m_bits):  # subnormal (e == 1 - bias)
        return s | n
    return s | ((e + bias) << m_bits) | (n - (1 << m_bits))


def fma_exact(a, b, c, fmt, mode):
    """IEEE fused multiply-add in fmt on words; NaN result returned as 'nan'."""
    A, B, C = decode(a, fmt), decode(b, fmt), decode(c, fmt)
    if 'nan' in (A[0], B[0], C[0]):
        return 'nan'
    pa, pb = A[0], B[0]
    psign = A[1] ^ B[1]
    if pa == 'inf' or pb == 'inf':
        other = pb if pa == 'inf' else pa
        if other != 'inf' and other == 0:
            return 'nan'  # inf * 0
        if C[0] == 'inf' and C[1] != psign:
            return 'nan'  # inf - inf
        return ('inf', psign)
    if C[0] == 'inf':
        return ('inf', C[1])
    p = pa * pb
    s = p + C[0]
    if s == 0:
        if p == 0 and C[0] == 0:
            zsign = psign if psign == C[1] else (1 if mode == 'rm' else 0)
        else:
            zsign = 1 if mode == 'rm' else 0
        return (Fraction(0), zsign)
    return (s, 1 if s < 0 else 0)


def word(res, fmt, mode):
    e_bits, m_bits = FMT[fmt]
    if res == 'nan':
        return CANON[fmt]
    if res[0] == 'inf':
        return (res[1] << (e_bits + m_bits)) | (((1 << e_bits) - 1) << m_bits)
    return encode(res[0], res[1], fmt, mode)


def ptx_bf16_fma(a, b, c, mode, relu):
    w = word(fma_exact(a, b, c, 'bf16', mode), 'bf16', mode)
    if relu:
        if (w & 0x7f80) == 0x7f80 and (w & 0x7f):
            return 0x7fff
        if w & 0x8000:
            return 0
    return w


def parse(op):
    """'fma.rz.relu.bf16x2' -> (mode, relu, pair)"""
    parts = op.split('.')
    return parts[1], 'relu' in parts, parts[-1] == 'bf16x2'


def expected(op, a, b, c):
    """Expected 32-bit output word (x2) or 16-bit word (scalar) per PTX semantics."""
    mode, relu, pair = parse(op)
    if pair:
        lo = ptx_bf16_fma(a & 0xffff, b & 0xffff, c & 0xffff, mode, relu)
        hi = ptx_bf16_fma(a >> 16, b >> 16, c >> 16, mode, relu)
        return lo | hi << 16
    return ptx_bf16_fma(a, b, c, mode, relu)


def fp16_reading_model(a, b, c, mode):
    """Model of the SASS ptxas emits for the scalar directed spellings: read the BF16 bit patterns as FP16, FFMA.<mode> in FP32, F2FP.F16 (round to nearest).
    Specials are modelled too: FP32 NaN results are canonical (0x7fffffff), F2FP of NaN gives 0x7fff."""
    r = fma_exact(a, b, c, 'f16', mode)
    if r == 'nan':
        return 0x7fff
    if r[0] == 'inf':
        return word(r, 'f16', 'rn')
    w32 = encode(r[0], r[1], 'f32', mode)  # FFMA rounds once to FP32 (cannot overflow: |a*b+c| < 2^33)
    v32 = decode(w32, 'f32')
    return encode(v32[0], v32[1], 'f16', 'rn')
