"""Check an emulator gather against fixed, independently specified FP32 ranges."""

import hashlib
import io
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def floats(values):
    return struct.pack(f"={len(values)}f", *values)


ZERO = bytes(4)
# Expected physical storage, then where the bad gather must differ from the good one.
CASES = (
    ("zero", ZERO * 1152, range(0)),
    ("last", ZERO * 1087 + floats([1]) + ZERO * 64, range(1023, 1024)),
    ("scratch", ZERO * 512 + floats([-float("inf")]) * 64 + ZERO * 576, range(512, 576)),
    ("ramp", floats(range(1, 1153)), range(512, 1024)),
)


def read_record(stream, label, expected, sentinel):
    guard = floats([sentinel] * 16)
    want = guard + expected + guard
    got = stream.read(len(want))
    if len(got) != len(want):
        raise ValueError(f"{label} truncated")
    if got != want:
        first = next(i for i, (a, b) in enumerate(zip(got, want)) if a != b)
        raise ValueError(f"{label} mismatch at byte {first} including leading guard")
    return got[64:-64]


def check(data):
    stream = io.BytesIO(data)
    for name, physical, changed in CASES:
        # Fixed byte intervals relative to the first logit, independent of producer pitch.
        expected = physical[:2048] + physical[2304:4352]
        read_record(stream, f"{name} raw", physical, -4096)
        good = read_record(stream, f"{name} packed", expected, -8192)
        bad = read_record(stream, f"{name} wrong pitch", physical[:4096], -16384)
        differences = [i // 4 for i in range(0, 4096, 4) if good[i:i+4] != bad[i:i+4]]
        if differences != list(changed):
            raise ValueError(f"{name} wrong-pitch differences {differences}")
        where = f"[{differences[0]}, {differences[-1] + 1})" if differences else "none"
        print(f"{name}: raw, packed and guards exact, wrong-pitch differences {where}")
    if stream.read(1):
        raise ValueError("unexpected trailing data")
    print(f"{len(data)} bytes sha256={hashlib.sha256(data).hexdigest()}")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "producer"
        if sys.argv[1:]:  # already built, by CMake
            exe = Path(sys.argv[1]).resolve(strict=True)
        else:
            subprocess.run(
                [
                    "g++", "-std=c++17", "-O1", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE",
                    "-fno-extern-tls-init", "-ffp-contract=off", "-Iemu", "-Iemu/include",
                    "emu/api.cpp", "emu/cuda_emu.cpp", "tests/shadow_draft/producer.cpp",
                    "-o", exe,
                ],
                cwd=ROOT, check=True, timeout=30,
            )
        check(subprocess.check_output([exe], timeout=5))


if __name__ == "__main__":
    main()
