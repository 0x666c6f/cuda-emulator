# SPDX-License-Identifier: Apache-2.0 AND MIT
# MXFP4-S2 layout derived from spark.cu, Copyright (c) 2026 André Ginja. See NOTICE.
"""Standalone packed_experts_give_the_bits_of_the_plain_ones sparse byte fixture."""

import ctypes
import functools
import hashlib
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PIN = "eff3b1e192c37b7dc3b488ab34ab483c58a8927a"
HEADER = "crates/sparkplug-cuda/kernels/k08_s2.cuh"
SOURCES = {
    HEADER: "70619919fdf21a4d19cebfbb2a0f1a2521642ea71b10070fef78b817187a5081",
    "crates/sparkplug-cuda/tests/packed_scales.rs": "5369633052342a3bc5068bd9ebf6404fe5a2f56615bee940261e6fc21dec0627",
    "crates/sparkplug-cuda/kernels/k08_s2.cu": "d3c2899e434786970a2ae1a4c06a1976f0f55d02200916343f4c347c6e8d9d2b",
    "crates/sparkplug-cuda/kernels/k06_experts.cu": "e2ccc70b6a6b965ce194929aeb2c7be148e8a5dd213c714c2dd3d16c6d5e2d58",
    "crates/sparkplug-cuda/kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    "crates/sparkplug-mxfp4s2/src/record.rs": "45ed05068ea624082fe5f0eaea45e83cea864af331981f171e4641ddc7273b23",
    "crates/sparkplug-mxfp4s2/src/scales.rs": "0a7e8be3e92ff40702482e943618c361e1bd182c232e98ed0d0d01c00727b5c3",
}
WINDOWS = (1, 2, 3, 4, 5, 8, 9, 16, 24, 120)
MID, LAT, PLANE = 4096, 768, 98304
GUARD = b"\xcd" * 128
MASK = (1 << 64) - 1
HALF, FLOAT, WORD = map(struct.Struct, ("<e", "<f", "<I"))
LIB = ctypes.CDLL("libm.so.6")
for func, count in ((LIB.sqrtf, 1), (LIB.tanhf, 1), (LIB.fmaf, 3)):
    func.restype = ctypes.c_float
    func.argtypes = [ctypes.c_float] * count


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def f(x):
    return FLOAT.unpack(FLOAT.pack(x))[0]


def bf(x):
    bits = WORD.unpack(FLOAT.pack(x))[0]
    high, low = divmod(bits, 65536)
    return high + int(low > 32768 or (low == 32768 and high % 2))


def mix(i):
    x = (i + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def exponents(e, stage, rows, groups):
    for r in range(rows):
        seed = (2 * e + stage) * 1_000_003 + r
        low = 116 + mix(seed) % 6
        far = mix(seed ^ 0xFA5) % 100 < (0, 5, 33)[e % 3]
        span = 4 + mix(seed ^ 0x51) % 5 if far else mix(seed ^ 0x52) % 4
        tail = bytes(low + mix(seed ^ (g << 40)) % (span + 1) for g in range(3, groups + 1))
        yield bytes((low, low + span)) + tail


def oracle_tables(first, second):
    """Build bytes from scalar deltas. Format 22 has no overflow array or rank."""
    live, stored = bytearray(PLANE), bytearray(61440)
    poisoned = bytearray()
    n = m = 0
    for i, row in enumerate(first):
        lo = min(row)
        if max(row) - lo > 3:
            require(n < 1674, "W1 overflow")
            struct.pack_into("<Q", live, 8 * i, (1 << 56) + n)
            stored[8 * i + 7] = 1
            start = 58112 + 24 * n
            live[start:start + 24] = row
            n += 1
            poisoned.extend(row)
        else:
            word = lo + sum((v - lo) << (8 + 2 * g) for g, v in enumerate(row))
            for table in (live, stored):
                struct.pack_into("<Q", table, 8 * i, word)
            poisoned.extend(b"\x5a" * 24)
    for i, row in enumerate(second):
        lo = min(row)
        if max(row) - lo > 3 or lo == 255:
            live[32768 + i] = 255
            poisoned.extend(row)
            m += 1
        else:
            live[32768 + i] = lo
            for g, v in enumerate(row):
                live[33536 + 32 * i + g % 32] |= (v - lo) << (2 * (g // 32))
            poisoned.extend(b"\x5a" * 128)
    stored[32768:58112] = live[32768:58112]
    return bytes(live), bytes(poisoned + stored), n, m


def routes(rows):
    ids, weights = bytearray([255] * (10 * rows)), [0.0] * (10 * rows)
    for t in range(rows):
        count = 6 + mix(rows ^ (t << 20)) % 5
        i = 977 * rows + 1009 * t
        chosen = []
        while len(chosen) < count:
            e = mix(i) % 12
            i += 1
            if e not in chosen:
                chosen.append(e)
        for s, e in enumerate(chosen):
            j = t * 10 + (s * 3 + t) % 10
            ids[j] = e
            weights[j] = f(f(0.05) + f(f(0.03) * s))
    return ids, weights


@functools.lru_cache(None)
def hidden(exponent, power):
    # The unique nonzero weight has E2M1 value +1. All inputs are positive powers of two.
    x = math.ldexp(1.0, power + exponent - 127)
    c = 16 * LIB.tanhf(x / 16)
    return HALF.pack(f(c * c) / 4)


def projection(e, first, second, phase):
    """Direct sparse gather from the plain rows only. Never uses the table or its decoder."""
    h = bytearray()
    for r, row in enumerate(first):
        col = (37 * r + 13 * e) % LAT
        h.extend(hidden(row[col // 32], 5 + (phase + col) % 3))
    values = []
    for r, row in enumerate(second):
        col = (37 * r + 13 * e) % MID
        a = HALF.unpack_from(h, 2 * col)[0]
        values.append(math.ldexp(a, row[col // 32] - 127))
    return h, values


def normalize(sums):
    # Scalar reduction tree in the same order as the 256-lane RMS epilogue.
    partial = []
    for i in range(256):
        total = 0.0
        for v in sums[i::256]:
            total = LIB.fmaf(v, v, total)
        partial.append(total)
    total = 0.0
    for start in range(0, 256, 32):
        warp = partial[start:start + 32]
        while len(warp) > 1:
            half = len(warp) // 2
            warp = [f(x + y) for x, y in zip(warp[:half], warp[half:])]
        total = f(total + warp[0])
    scale = f(1 / LIB.sqrtf(f(f(total / LAT) + f(1e-5))))
    out = bytearray()
    for j, v in enumerate(sums):
        weight = bf(f(0.8) + f(f(0.05) * (j % 7)))
        x = f(f(v * scale) * FLOAT.unpack(WORD.pack(weight << 16))[0])
        require(math.isfinite(x) and bf(x) < 0x7f80, "invalid BF16 result")
        out.extend(struct.pack("<H", bf(x)))
    return out


def expected(rows, ids, weights, projections):
    h, y, out = bytearray(), bytearray(), bytearray()
    for token in range(rows):
        sums = [0.0] * LAT
        for slot in range(token * 10, token * 10 + 10):
            e = ids[slot]
            if e == 255:
                h.extend(bytes(MID * 2))
                y.extend(bytes(LAT * 4))
                continue
            row, values = projections[e, token % 3]
            h.extend(row)
            for j, value in enumerate(values):
                a = f(value * weights[slot]) * 4
                y.extend(FLOAT.pack(a))
                sums[j] = f(sums[j] + a)
        out.extend(normalize(sums))
    return h, y, out


def fixture():
    raw, images, installed, projections = bytearray(), bytearray(), bytearray(), {}
    counts = [0, 0, 0]
    for e in range(12):
        first = list(exponents(e, 0, MID, 24))
        second = list(exponents(e, 1, LAT, 128))
        raw.extend(b"".join(first + second))
        image, record, n, m = oracle_tables(first, second)
        counts = [counts[0] + n, counts[1] + m, max(counts[2], n)]
        images.extend(image)
        installed.extend(image + record)
        for phase in range(3):
            projections[e, phase] = projection(e, first, second, phase)

    inputs, want = bytearray(raw), {}
    for rows in WINDOWS:
        ids, weights = routes(rows)
        inputs.extend(ids)
        inputs.extend(struct.pack(f"<{len(weights)}f", *weights))
        want[rows] = expected(rows, ids, weights, projections)
    require(WINDOWS[-1] == 120 and raw[0] == 117 and 0 in ids, "mutant precondition")
    # Stale W1 read at expert 0, row 0, group 0. The near byte 0x5a makes h[0] round to zero.
    damaged = want[120][0].copy()
    for slot, expert in enumerate(ids):
        if expert == 0:
            at = 2 * MID * slot
            require(damaged[at:at + 2] == bytes((0, 12 + 8 * ((slot // 10) % 3))), "unexpected clean h")
            damaged[at:at + 2] = b"\0\0"
    return inputs, raw, struct.pack("<3I", *counts) + images, installed, want, damaged, 2 * MID * ids.index(0) + 1


def compare(stream, name, want):
    got = stream.read(len(want))
    require(len(got) == len(want), f"truncated {name}")
    if got != want:
        i = next(i for i, (a, b) in enumerate(zip(got, want)) if a != b)
        raise ValueError(f"{name} byte {i}: expected {want[i]}, got {got[i]}")
    return got


def check(binary):
    inputs, raw, images, installed, expected_bytes, damaged, first = fixture()
    print(f"input SHA256 {sha(inputs)}, predicted stale h payload byte {first}", flush=True)
    for rows, arrays in expected_bytes.items():
        print(rows, "expected h/y/out SHA256", *(sha(a) for a in arrays))
    with tempfile.TemporaryFile() as stream:
        subprocess.run([binary], input=inputs, stdout=stream, timeout=90, check=True)
        stream.seek(0)
        compare(stream, "counts and images", images)
        print("far counts", struct.unpack_from("<3I", images), "images SHA256", sha(images[12:]))
        for layout in ("plain", "beside", "installed", "stored"):
            if layout == "installed":
                compare(stream, "installed and stored planes, poison and padding", installed)
            compare(stream, layout + " exponents", raw)
            for rows, arrays in expected_bytes.items():
                for label, payload in zip(("h", "y", "out"), arrays):
                    compare(stream, f"{layout} {rows} {label}", GUARD + payload + GUARD)
            print(layout, "matched all exponents and ten guarded h/y/out triples")
        corrupt = raw.copy()
        corrupt[0] = 90
        compare(stream, "stale exponents", corrupt)
        got = compare(stream, "stale h", GUARD + damaged + GUARD)[128:-128]
        clean = expected_bytes[120][0]
        require(got[:first] == clean[:first] and got[first] != clean[first], "wrong mutant location")
        require(not stream.read(1), "extra output")
        print(f"REJECTED stale format 22 exponent at 0 (117 -> 90), first h byte {first} ({clean[first]} -> 0)")


def main(source):
    require(sys.byteorder == "little", "requires little endian")
    head = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    require(head == PIN, "consumer commit changed")
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        for path, digest in SOURCES.items():
            data = (source / path).read_bytes()
            require(sha(data) == digest, f"source changed: {path}")
            if path == HEADER:
                (tmp / "k08_s2.cuh").write_bytes(data)
        binary = tmp / "packed"
        subprocess.run([
            "g++", "-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE",
            "-fno-extern-tls-init", "-I", tmp, "-Iemu", "-Iemu/include", "emu/api.cpp", "emu/cuda_emu.cpp",
            "tests/packed_experts/launch.cpp", "-o", binary,
        ], cwd=ROOT, timeout=60, check=True)
        check(binary)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: check.py SPARKPLUG_ROOT")
    main(Path(sys.argv[1]).resolve(strict=True))
