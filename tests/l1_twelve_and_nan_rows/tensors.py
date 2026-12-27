"""The tensors of a case of Sparkplug's tests/m2_l1.rs, from its seed: INT4 head, Q2 codes, Q2 parameters, BF16 activation rows.

Written from the Rust of daa208b9: Rng (sparkplug-format fixture.rs), quantize_group and pack (formats/int4.rs), quantize_row and
build_tile (sparkplug-cuda levers/l1_draft_screen.rs), host and activations (tests/m2_l1.rs). An FP32 operation is the FP64 one, rounded: for one
sum, difference, product or quotient of FP32 numbers that gives the bits of FP32."""
import struct

FP32, FP16, WORD = struct.Struct("<f"), struct.Struct("<e"), struct.Struct("<I")
MASK = 2 ** 64 - 1


def f32(value):
    return FP32.unpack(FP32.pack(value))[0]


def fp16(value):
    return FP16.unpack(FP16.pack(value))[0]


def to_bf16(value):
    """The bits of an FP32 number in BF16, halves to even"""
    bits, = WORD.unpack(FP32.pack(value))
    return bits + 0x7FFF + (bits >> 16 & 1) >> 16


def bf16(bits):
    return FP32.unpack(WORD.pack(bits << 16))[0]


NORMAL, SPREAD = f32(1.7320508), f32(0.05)
SHRINKS = [f32(s) for s in (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76)]
FACTORS = [f32(s) for s in (0.70, 0.85, 1.00)]


class Rng:
    def __init__(self, seed):
        self.state = seed ^ 0x5EED5EED5EED5EED

    def next(self):
        self.state = z = self.state + 0x9E3779B97F4A7C15 & MASK
        z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9 & MASK
        z = (z ^ z >> 27) * 0x94D049BB133111EB & MASK
        return z ^ z >> 31

    def normal(self):
        total = 0.0
        for _ in range(4):
            total = f32(total + (self.next() >> 40) / 2 ** 24)
        return f32(f32(total - 2.0) * NORMAL)


def quantize_group(weights):
    """(codes, zero point, bits of the scale) of 32 weights: the first range of the smallest squared error"""
    low, high, best = min(0.0, *weights), max(0.0, *weights), None
    for shrink in SHRINKS:
        bits = to_bf16(max(f32(f32(f32(high - low) * shrink) / 15.0), 2.0 ** -126))
        scale = bf16(bits)
        zero = min(max(round(f32(f32(-low * shrink) / scale)), 0), 15)
        codes, error = [min(max(round(f32(w / scale)) + zero, 0), 15) for w in weights], 0.0
        for code, w in zip(codes, weights):
            off = f32(f32((code - zero) * scale) - w)
            error = f32(error + f32(off * off))
        if best is None or error < best[0]:
            best = error, codes, zero, bits
    return best[1:]


def quantize_row(values):
    """(codes, step, offset) of 64 values: the first of nine ranges with the smallest squared error"""
    low, high, total, best = min(values), max(values), 0.0, None
    for v in values:
        total = f32(total + v)
    center = f32(total / 64.0)
    for lower in FACTORS:
        for upper in FACTORS:
            offset = fp16(f32(center + f32(f32(low - center) * lower)))
            step = fp16(f32(f32(f32(center + f32(f32(high - center) * upper)) - offset) / 3.0))
            by, stored = max(step, f32(1e-12)), [fp16(f32(f32(q * step) + offset)) for q in range(4)]
            codes, error = [min(max(round(f32(f32(v - offset) / by)), 0), 3) for v in values], 0.0
            for code, v in zip(codes, values):
                off = f32(stored[code] - v)
                error = f32(error + f32(off * off))
            if best is None or error < best[0]:
                best = error, codes, step, offset
    return best[1:]


def head_row(weights):
    int4 = [quantize_group(weights[c:c + 32]) for c in range(0, len(weights), 32)]
    stored = [bf16(to_bf16(f32((code - zero) * bf16(scale)))) for codes, zero, scale in int4 for code in codes]
    return int4, [quantize_row(stored[c:c + 64]) for c in range(0, len(stored), 64)]


def worked_examples():
    """Those of Sparkplug's own unit tests"""
    clipped = [0.265625, -1.234375, 0.609375, -0.046875, -0.515625, 0.625, 1.0, -1.375, -0.15625, -1.15625, -0.125, 1.0, 1.1875, 1.03125, -0.984375, -0.765625,
               0.375, -0.390625, -0.328125, -0.34375, -0.046875, 1.453125, -2.03125, -0.15625, 0.15625, 0.9375, -0.609375, 0.578125, -0.40625, -0.8125, -1.421875,
               1.03125]
    codes, zero, scale = quantize_group([f32(i / 31.0) for i in range(32)])
    assert (codes[0], codes[31], zero, scale) == (0, 15, 0, 0x3D89)
    want = [10, 3, 12, 9, 6, 12, 14, 2, 8, 3, 8, 14, 15, 14, 4, 5, 11, 7, 7, 7, 9, 15, 0, 8, 10, 14, 6, 12, 7, 5, 2, 14]
    assert quantize_group(clipped) == (want, 9, 0x3E51)
    codes, step, offset = quantize_row([i * 13 % 64 / 32.0 - 1.0 for i in range(64)])
    assert (codes[:8], struct.pack("<2e", step, offset)) == ([0, 0, 1, 2, 3, 0, 0, 1], struct.pack("<2H", 0x3759, 0xB9A3))


def tensors(v, d, rows, seed, pool, nan_row=None, zero_row=None):
    """The bytes; `pool` has a map() for the head's rows"""
    worked_examples()
    rng = Rng(seed)
    weights = [[f32(rng.normal() * SPREAD) for _ in range(d)] for _ in range(v)]
    made = list(pool.map(head_row, weights, chunksize=16))
    head, codes, params = bytearray(), bytearray(), bytearray()
    for t in range(0, v, 16):
        tile = made[t:t + 16]
        # WEIGHT_FORMAT.md 6.3 and 6.7: element e of a word is of row lane / 4, plus 8 if e & 2
        for i in range(2 * d):
            lane, word = i % 32, 0
            for e in range(8):
                column = i // 32 * 16 + (e >> 2) * 8 + lane % 4 * 2 + e % 2
                word |= tile[lane // 4 + (e & 2) * 4][0][column // 32][0][column % 32] << 4 * e
            head += WORD.pack(word)
        for g in range(d // 32):
            head += struct.pack("<16H", *(int4[g][2] for int4, _ in tile))
        for g in range(d // 32):
            head += struct.pack("<Q", sum(int4[g][1] << 4 * r for r, (int4, _) in enumerate(tile)))
        head += bytes(-len(head) % 128)
        for i in range(d):
            lane, word = i % 32, 0
            for e in range(8):
                q2, column = tile[lane // 4 + (e & 2) * 4][1][i // 64][0], i % 64 // 32 * 32 + (e >> 2) * 8 + lane % 4 * 2 + e % 2
                word |= q2[column] << 2 * e | q2[column + 16] << 2 * e + 16
            codes += WORD.pack(word)
        for g in range(d // 64):
            params += b"".join(struct.pack("<2e", *q2[g][1:]) for _, q2 in tile)
    x = [[to_bf16(rng.normal()) for _ in range(d)] for _ in range(rows)]
    if nan_row is not None:  # both after every number is drawn
        x[nan_row] = [0x7FC0] * d
    if zero_row is not None:
        x[zero_row] = [0] * d
    return bytes(head + codes + params) + b"".join(struct.pack(f"<{d}H", *row) for row in x)
