# SPDX-License-Identifier: Apache-2.0
"""A dense integer dot product. No emulator, fragment map, or staged digits."""
import hashlib
import operator
import struct

N, K, ROWS = 4096, 3072, 3
G = K // 32
STRIDE = G * 296  # already a multiple of 128


def bf(x):
    bits = struct.unpack('<I', struct.pack('<f', x))[0]
    if bits & 65535:
        raise ValueError('inexact BF16 input')
    return struct.pack('<H', bits >> 16)


def fixture():
    # Separate deterministic streams. All activations are exact multiples of 1/64.
    x = [[v % 255 - 127 for v in hashlib.shake_256(b'commit/x/' + bytes([r])).digest(K)]
         for r in range(ROWS)]
    activations = b''.join(bf(v / 64) for row in x for v in row)
    weights = bytearray(N // 16 * STRIDE)
    outputs = [bytearray() for _ in x]
    for n in range(N):
        pairs = hashlib.shake_256(b'commit/w/' + struct.pack('<I', n)).digest(K // 2)
        zero = (n * 7 + n // 16) % 16
        scale = 2.0 ** (n % 6 - 3)
        # Work from the logical matrix, before the independent tile permutation.
        coeff = [v - zero for pair in pairs for v in (pair & 15, pair >> 4)]
        for row, out in zip(x, outputs):
            dot = sum(map(operator.mul, coeff, row))
            out.extend(struct.pack('<f', dot * scale / 64))
        # formats/int4.rs pack and formats/mod.rs to_words. One byte per pair.
        base, lane = (n // 16) * STRIDE, n % 16
        for p in range(8):
            start = base + (lane % 8) * 16 + (p % 4) * 4 + lane // 8 + 2 * (p // 4)
            weights[start:base + 256 * G:128] = pairs[p::8]
        s = bf(scale)
        for group in range(G):
            off = base + G * 256 + group * 32 + lane * 2
            weights[off:off + 2] = s
            weights[base + G * 288 + group * 8 + lane // 2] |= zero << (4 * (lane % 2))
    add = bf(0.75) * (ROWS * N)  # supplied but ignored by the FP32 store
    return bytes(weights) + activations + add, list(map(bytes, outputs))
