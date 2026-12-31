"""Exact expectations for the retained k_expert_reduce CPU corpus."""
from fractions import Fraction
from struct import pack

from rational import decode, rn


def round_word(x, p=23):
    """Round a finite rational to binary32 or BF16, ties to even."""
    if not x:
        return 0
    n, d = abs(x.numerator), x.denominator
    e = n.bit_length() - d.bit_length()
    if (n << max(0, -e)) < (d << max(0, e)):
        e -= 1
    shift = p - max(e, -126)
    divisor = d << max(0, -shift)
    q, remainder = divmod(n << max(0, shift), divisor)
    if 2 * remainder > divisor or (2 * remainder == divisor and q & 1):
        q += 1
    exponent = max(e + 127, 1)
    return ((x < 0) << (p + 8)) | (((exponent - 1) << p) + q)


def add(a, b):
    return round_word(decode(a) + decode(b))


def generate(width, ids):
    state = 48289
    next_row = 0
    for _ in range((width - 256) * 4096):
        state = (1664525 * state + 1013904223) & 0xffffffff
    for index in ids:
        for _ in range((index - next_row) * width):
            state = (1664525 * state + 1013904223) & 0xffffffff
        row = []
        for _ in range(width):
            state = (1664525 * state + 1013904223) & 0xffffffff
            row.append(Fraction((state >> 8) - 8388608, 1 << 22))
        yield row
        next_row = index + 1


def trace(values, fused, reverse):
    lanes = [0] * 256
    for col, value in enumerate(values):
        lane = col % 256
        product = value * value
        if not fused:
            product = decode(round_word(product))
        lanes[lane] = round_word(decode(lanes[lane]) + product)
    partials = lanes.copy()
    for step in (16, 8, 4, 2, 1):
        for warp in range(0, 256, 32):
            for lane in range(warp, warp + step):
                partials[lane] = add(partials[lane], partials[lane + step])
    warps = partials[::32]
    total = 0
    for word in warps[::-1] if reverse else warps:
        total = add(total, word)
    arg = add(round_word(decode(total) / len(values)), round_word(Fraction(1, 1000000)))
    root = rn(decode(arg), root=True)
    reciprocal = round_word(1 / decode(root))
    outputs = [round_word(decode(round_word(value * decode(reciprocal))), 7) for value in values]
    return lanes + warps + [total, arg, root, reciprocal], outputs


def input_bytes(rows):
    return b"".join(pack(f"<{len(row)}I", *map(round_word, row)) for row in rows)


def replay_bytes(traces, width):
    return (b"".join(pack("<268I", *fp32) for fp32, _ in traces) +
            b"".join(pack(f"<{width}H", *bf16) for _, bf16 in traces))
