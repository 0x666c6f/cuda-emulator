"""Check synthetic vision::norms launches against an independent ordered FP32 oracle."""

import ctypes
import hashlib
import math
import struct
import subprocess
import sys
from pathlib import Path

# Frozen SHA-256 of FP32 inputs, BF16 weights and ordered FP32 reference, in that order.
# These predate the emulator fixture. No block reduction or launch output sets the expectation.
FROZEN = {
    (1, 8): (
        "3d98fbd0517f5ca4fbf78ca52995f4d6f797b3dc91703cc3775a92d1573a03c8",
        "14b80c60730f634dcf3af26a16882b8bebdfa12962a434fd2901a85e30652367",
        "8001de345dfbc58b0e45857260ff3e36378df79ed886f377c0190550e4fc0b9d",
    ),
    (3, 200): (
        "dba405f119909e3cc3823121a52bfe7af161385f4dab4dd81ccfda1ee86527d1",
        "ed965af9285671b3d94c0315e51820db3b0687cca881ec6091ff8c963444eaec",
        "0ac3f03586c8d80da64f76aae1ec0bd3f07586ad21e7e96db0c013f03b76e4db",
    ),
    (500, 256): (
        "294c9859243bbe8fa6ff413c8b052ee6d9fc539e6377a6dd4adb8d61ce1d8de2",
        "58afba5557100d7ed99d9fc23054861200170a1a9796cee53cfd233553e027a4",
        "93a03f84100530c8bd3143e37018b3cc5445d22761014e53fa82e3c0e0c7c637",
    ),
    (77, 2048): (
        "d54cd0fb5965e8cd80f65a3316be872da848169da45fe5fd03e169e14240f21d",
        "182453324b6bf695b15a887d1e909f54361e28bb960e7e219d0f3909858c1fb3",
        "3a37e91aedddbe8d605696ef1ef18bdb144069d69dab8c264aefaf34c697a596",
    ),
}
CASES = ((1, 8), (3, 200), (500, 256), (77, 2048))
F32 = struct.Struct("<f")
U32 = struct.Struct("<I")
U16 = struct.Struct("<H")
GUARD = F32.pack(12_345.5) * 32
OFFSET = len(GUARD)
MASK = (1 << 64) - 1
EPS = F32.unpack(F32.pack(1e-5))[0]
TOLERANCE = 1e-6

libm = ctypes.CDLL("libm.so.6")
sqrtf = libm.sqrtf
sqrtf.argtypes = [ctypes.c_float]
sqrtf.restype = ctypes.c_float


def f32(value):
    return F32.unpack(F32.pack(value))[0]


def pack_f32(values):
    return b"".join(F32.pack(value) for value in values)


def unpack_f32(data):
    return [value for (value,) in F32.iter_unpack(data)]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def noise(count, seed):
    state = ((seed * 0x9E3779B97F4A7C15) & MASK) | 1
    for _ in range(count):
        state ^= (state << 13) & MASK
        state ^= state >> 7
        state ^= (state << 17) & MASK
        yield f32((state >> 40) / 8_388_608.0 - 1.0)


def bf16_bytes(values):
    words = (U32.unpack(F32.pack(value))[0] for value in values)
    return b"".join(U16.pack((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) for bits in words)


def unpack_bf16(data):
    return [F32.unpack(U32.pack(bits << 16))[0] for (bits,) in U16.iter_unpack(data)]


def fixture(rows, width):
    inputs = []
    for i, value in enumerate(noise(rows * width, 9)):
        if i % 97 == 3:
            value = f32(300.0 * value)
        if i // width == rows - 1:
            value = f32(value * 1200.0)
        if rows > 2 and i // width == rows // 2:
            value *= 0.0
        inputs.append(value)
    weights = bf16_bytes(f32(1.0 + value / 4.0) for value in noise(width, 5))
    return pack_f32(inputs), weights


def row_scale(square_sum, width):
    return f32(1.0 / sqrtf(f32(f32(square_sum / width) + EPS)))


def ordered_reference(x, weights):
    """Match the Rust reference's left-to-right FP32 multiply, then add."""
    width = len(weights)
    expected = []
    for start in range(0, len(x), width):
        row = x[start:start + width]
        total = 0.0
        for value in row:
            total = f32(total + f32(value * value))
        scale = row_scale(total, width)
        expected.extend(f32(f32(value * scale) * weight) for value, weight in zip(row, weights))
    return expected


def relative(got, expected):
    """Use the original per-case FP64 relative L2 reduction and finite rule."""
    if len(got) != len(expected):
        raise ValueError("wrong number of FP32 elements")
    diff = norm = 0.0
    for actual, want in zip(got, expected):
        delta = actual - want
        diff += delta * delta
        norm += want * want
    error = math.sqrt(diff / max(norm, float.fromhex("0x1.0p-1022")))
    return error if math.isfinite(error) else math.inf


def guarded(data):
    return GUARD + data + GUARD


def launch(binary, shape, layout, mode, x, weights, expected):
    # The writable payload is always last. In-place has no separate output allocation.
    before = guarded(weights) + guarded(x)
    if layout == "separate":
        before += guarded(F32.pack(math.nan) * len(expected))
    start = len(before) - OFFSET - len(x)
    label = f"{shape} {layout} {mode}"
    after = subprocess.run([binary, shape, layout, mode], input=before, stdout=subprocess.PIPE, check=True).stdout
    if len(after) != len(before):
        raise ValueError(f"{label}: short or extra output")
    if after[:start] != before[:start]:
        raise ValueError(f"{label}: weights, separate input or leading guard changed")

    payload = after[start:-OFFSET]
    error = relative(unpack_f32(payload), expected)
    if not math.isfinite(error):
        raise ValueError(f"{label}: nonfinite output or error")
    faults = set()
    if error >= TOLERANCE:
        faults.add("wrong-output")
    if after[-OFFSET:] != GUARD:
        faults.add("guard")
    if faults != (set() if mode == "clean" else {mode}):
        raise ValueError(f"{label}: unexpected fault set {sorted(faults)}, relative L2 {error}")
    if mode == "guard" and after[-OFFSET:] != bytes([GUARD[0] ^ 1]) + GUARD[1:]:
        raise ValueError(f"{label}: unexpected guard damage")

    verdict = "PASS" if not faults else "REJECTED"
    print(f"{label} {verdict} relative_l2={error:.17g} output_sha256={sha(payload)}")
    return payload


def main(binary):
    if sys.byteorder != "little":
        raise SystemExit("fixture requires a little-endian host")
    if tuple(FROZEN) != CASES:
        raise ValueError("incomplete or unexpected fixture inventory")
    for rows, width in CASES:
        shape = f"{rows}x{width}"
        x, weights = fixture(rows, width)
        expected = ordered_reference(unpack_f32(x), unpack_bf16(weights))
        if (sha(x), sha(weights), sha(pack_f32(expected))) != FROZEN[rows, width]:
            raise ValueError(f"{shape}: inputs, weights or ordered reference changed")
        separate = launch(binary, shape, "separate", "clean", x, weights, expected)
        alias = launch(binary, shape, "in-place", "clean", x, weights, expected)
        if alias != separate:
            raise ValueError(f"{shape}: in-place and separate FP32 bits differ")
        if (rows, width) == (77, 2048):
            launch(binary, shape, "separate", "wrong-output", x, weights, expected)
            damaged = launch(binary, shape, "in-place", "guard", x, weights, expected)
            if damaged != alias:
                raise ValueError(f"{shape}: guard fault changed the output payload")
    print("vision::norms: eight clean CPU launches matched and both faults were rejected")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 check.py LAUNCH_BINARY")
    main(Path(sys.argv[1]).resolve(strict=True))
