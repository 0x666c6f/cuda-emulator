# SPDX-License-Identifier: Apache-2.0
"""A finite BF16 case with all digit pairs active and exact per-pair scaled sums."""
import hashlib
import struct

BIAS = 0x4B400000
GUARD = b"\xad" * 128
PARTS = 12 * 4 * 64 * 4
Y = 4 * 64 * 4
RECORD = struct.Struct("<14I")
TRACE = 4 * 12 * 32 * 48 * RECORD.size
FAULTS = ("clean", "A", "B", "C", "AB")


def word(values):
    return int.from_bytes(bytes(v & 255 for v in values), "little")


def columns(t, step):
    return [step * 16 + t * 2 + j for j in (0, 1, 8, 9)]


def activation(m, g):
    data = hashlib.shake_256(bytes([m, g])).digest(64)
    x, pairs = [], []
    for k in range(32):
        # Peak exponent 127. The smallest shift leaves an integral fixed-point value.
        shift = 0 if k == 0 else data[k + 32] % 23
        b = data[k]
        x.append(((b >> 7) << 15) | ((127 - shift) << 7) | (b & 127))
        value = (128 + (b & 127)) << (22 - shift)
        if b >= 128:
            value = -value
        # Each pair represents [-136,119]. Pick its unique residue modulo 256.
        digits = []
        for _ in range(4):
            value, digit = divmod(value + 136, 256)
            digits.append(digit - 136)
        if value:
            raise ValueError("outside the eight signed digits")
        pairs.append(digits)
    return struct.pack("<32H", *x), pairs


def weights(tile, g):
    # Logical [output, k], independent of the word unpacking in the kernel.
    data = hashlib.shake_256(bytes([0xA5, tile, g])).digest(528)
    z = [v % 16 for v in data[512:]]
    q = [[data[32 * r + k] % 16 for k in range(32)] for r in range(16)]
    codes = bytearray()
    for step in (0, 1):
        for lane in range(32):
            a, b, c, d = columns(lane % 4, step)
            for i, j in ((a, b), (c, d)):
                for r in (lane // 4, lane // 4 + 8):
                    codes.append(q[r][i] + 16 * q[r][j])
    zp = bytes(a + 16 * b for a, b in zip(z[::2], z[1::2]))
    return codes, zp, [[v - zero for v in row] for row, zero in zip(q, z)]


def inputs():
    w, x = bytearray(), bytearray()
    for tile in range(4):
        zeros = bytearray()
        for g in range(192):
            codes, zp, _ = weights(tile, g)
            w.extend(codes)
            zeros.extend(zp)
        w.extend(b"\x80\x3f" * (192 * 16))  # scales 1
        w.extend(zeros)
    for m in range(4):
        for g in range(192):
            x.extend(activation(m, g)[0])
    prefix = GUARD + w + GUARD + x + GUARD
    return prefix + b"\xee" * (32 * 16 * 2304 * 4) + GUARD + b"\xee" * Y + GUARD + b"\xcd" * TRACE


def single(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def expected(fault):
    # Layout of the operand tape follows PTX. D comes instead from scalar
    # products over logical K, with the activation offset already removed.
    flip_a, flip_b = int("A" in fault), int("B" in fault)
    trace = bytearray(TRACE)
    parts = [0.] * (12 * 256)
    for tile in range(4):
        for g in range(192):
            split, local = divmod(g, 16)
            if not local:
                sums = [[[0] * 4 for _ in range(16)] for _ in range(4)]
            diff = weights(tile, g)[2]
            digits = [activation(m, g)[1] for m in range(4)]
            ones = list(map(sum, diff))
            bias = [BIAS - 8 * ones[r ^ (8 if fault == "C" else 0)] for r in range(16)]
            for lane in range(32):
                u, t = divmod(lane, 4)
                rows = (u, u + 8)
                a = [word(diff[r][k] for k in columns(t, s ^ flip_a)) for s in (0, 1) for r in rows]
                pos = (((tile * 12 + split) * 32 + lane) * 48 + local * 3) * RECORD.size
                RECORD.pack_into(trace, pos, *a, 0x01010101, 0x01010101, 0, 0, 0, 0,
                                 *(ones[r] & 0xFFFFFFFF for r in rows for _ in range(2)))
                for q in range(2):
                    b = [word(digits[2*q + u%2][k][u//2] + 8 for k in columns(t, s ^ flip_b)) for s in (0, 1)]
                    d = []
                    for r in rows:
                        for m in (2*q, 2*q + 1):
                            offset = 16 * (flip_a ^ flip_b)
                            dot = sum(v * digits[m][k ^ offset][t] for k, v in enumerate(diff[r]))
                            val = dot + bias[r] - BIAS + 8 * ones[r]
                            d.append(BIAS + val)
                            sums[m][r][t] += val
                    pos += RECORD.size
                    RECORD.pack_into(trace, pos, *a, *b, *(bias[r] for r in rows for _ in range(2)), *d)
            if local == 15:
                for m, matrix in enumerate(sums):
                    for r, pairs in enumerate(matrix):
                        # Each subtotal fits 24 significant bits. Only the pair
                        # exchanges and split reduction can require rounding.
                        a, b, c, d = (v * 2.0**(8*t - 29) for t, v in enumerate(pairs))
                        parts[256*split + 64*m + 16*tile + r] = single(single(a+b) + single(c+d))
    y = [0.] * 256
    for i, v in enumerate(parts):
        y[i % 256] = single(y[i % 256] + v)
    return bytes(trace), struct.pack("<3072f", *parts), struct.pack("<256f", *y)
