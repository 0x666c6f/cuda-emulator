"""Exact dyadic predictions for the synthetic MXFP8 reduction, including four deliberately wrong grids."""
import struct
import subprocess
import sys

ROWS, GROUPS, WIDTH = 8, 33, 32
MODES = ("normal", "early scale", "reverse groups", "reverse terms", "late round")
TRACE = struct.Struct("<34I2H")  # 33 partials, total, rounded total, residual output


def inputs():
    codes = bytearray(ROWS * GROUPS * WIDTH)
    scales = bytearray([1]) * (ROWS * GROUPS)  # all-zero groups get exponent -126

    def group(row, g, scale, entries):
        scales[row * GROUPS + g] = scale
        for c, code in entries.items():
            codes[(row * GROUPS + g) * WIDTH + c] = code

    # Last and first groups straddle the top online exponent boundary.
    group(0, 32, 247, {0: 0x72, 31: 0xf7})  # +160, -240
    group(7, 0, 246, {0: 0x7a, 31: 0x7e})   # +320, +448
    group(6, 32, 247, {0: 0x72, 31: 0x77})  # genuine overflow

    group(1, 0, 144, {1: 0x78})
    group(1, 16, 144, {30: 0xf8})
    group(1, 32, 119, {31: 0x78})
    group(2, 0, 127, {1: 0x78, 2: 0xf8, 29: 0x01})
    group(3, 31, 1, {4: 0x78})
    group(5, 1, 118, {1: 0x7e, 31: 0x81})
    activations = bytearray()
    for g in range(GROUPS):
        pairs = {c: 0x78 if c % 2 == 0 else 0x74 for c in range(6, 26)}
        if g == 32:
            pairs[31] = 0x5a  # 20
        group(4, g, 115 - g % 2, pairs)

        x = [0x3f80] * WIDTH
        x[0] = 0xbfe0 if g == 0 else 0x3fe0  # -7/4 at the first group, +7/4 at the last
        x[4], x[29] = 0x3b00, 0x3b80  # 2^-9, 2^-8
        x[6:26] = ([0x3f40, 0xbfa0] if g % 2 == 0 else [0xbf40, 0x3fa0]) * 10
        activations.extend(struct.pack("<32H", *x))
    residual = [0] * ROWS
    residual[4] = 0x3f80
    return bytes(codes + scales + activations) + struct.pack("<8H", *residual)


def bits(x):
    # Every finite argument is exactly representable, including the FP32 subnormal.
    return struct.unpack("<I", struct.pack("<f", x))[0]


def expected(mode):
    # Independent closed forms. No E4M3 decoder, floating accumulation or BF16 converter.
    p = [[0] * GROUPS for _ in range(ROWS)]
    p[0][32] = bits(40 * 2**120)       # 160 * 7/4 - 240
    p[7][0] = bits(-112 * 2**119)      # 320 * (-7/4) + 448
    p[6][32] = 0x7f800000
    p[1][0], p[1][16], p[1][32] = bits(2**25), bits(-2**25), bits(1)
    p[2][0] = bits(2**-17)             # 256 - 256 + 2^-9 * 2^-8
    p[3][31] = bits(2**-127)           # 256 * 2^-9 * 2^-126
    p[5][1] = bits(7/8 - 2**-18)
    # Ten pairs per group: 10 * (256 * 3/4 - 192 * 5/4) = -480.
    # In 1/4096 units: 17 * -480 + 16 * 240 + 20 = -4300.
    p[4] = [bits(-480/4096), bits(240/4096)] * 16 + [bits(-460/4096)]
    total = [p[0][32], bits(1), p[2][0], p[3][31], bits(-4300/4096), p[5][1], p[6][32], p[7][0]]
    rounded = [0x7e20, 0x3f80, 0x3700, 0x0040, 0xbf86, 0x3f60, 0x7f80, 0xfe60]

    if mode == "early scale":
        p[0][32] = total[0] = 0x7f800000
        p[7][0] = total[7] = 0xff800000
        rounded[0], rounded[7] = 0x7f80, 0xff80
    elif mode == "reverse groups":
        # -2^25 + 1 ties back to -2^25 before the opposite group arrives.
        total[1] = rounded[1] = 0
    elif mode == "reverse terms":
        # -256 + 2^-17 also ties back to the even power of two.
        p[2][0] = total[2] = rounded[2] = 0
    elif mode not in ("normal", "late round"):
        raise ValueError(mode)

    out = rounded.copy()
    # -134/128 + 1 = -3/64. Skipping the first rounding yields -204/4096.
    out[4] = 0xbd4c if mode == "late round" else 0xbd40
    return [TRACE.pack(*p[r], total[r], rounded[r], out[r]) for r in range(ROWS)]


def check(data):
    size = len(MODES) * ROWS * TRACE.size
    if len(data) != size:
        raise ValueError(f"received {len(data)} bytes, need {size}")
    clean = expected("normal")
    for m, mode in enumerate(MODES):
        distinguished = []
        for r, want in enumerate(expected(mode)):
            offset = (m * ROWS + r) * TRACE.size
            got = data[offset:offset + TRACE.size]
            if got != want:
                for i, (a, b) in enumerate(zip(TRACE.unpack(got), TRACE.unpack(want))):
                    if a != b:
                        raise ValueError(f"{mode} row {r} field {i}: got {a:x}, expected {b:x}")
            if got[-2:] != clean[r][-2:]:
                distinguished.append(r)
        if distinguished != ([], [0, 7], [1], [2], [4])[m]:
            raise ValueError(f"{mode} did not distinguish the required BF16 outputs")


if __name__ == "__main__":
    result = subprocess.run([sys.argv[1]], input=inputs(), capture_output=True, check=True, timeout=30)
    if result.stderr:
        raise RuntimeError(result.stderr)
    check(result.stdout)
    print("MXFP8: 8 rows, 33 groups, 4 distinct faults detected at BF16 output")
