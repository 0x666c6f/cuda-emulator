# SPDX-License-Identifier: Apache-2.0
"""Independent lane-by-lane integer reference with one final reduction modulo 2^32."""
import argparse
from hashlib import sha256
from pathlib import Path
import random
import struct
import subprocess
import sys

MASK = (1 << 32) - 1
BYTE = (0, 1, 0x7f, 0x80, 0xfe, 0xff)
SHORT = (0, 1, 0x7fff, 0x8000, 0x8001, 0xfffe, 0xffff)
ACC = (0, 1, 0x7ffffffe, 0x7fffffff, 0x80000000, 0x80000001, 0xffffffff)


def inputs():
    # Exhaust every byte pair separately at each DP4A lane position.
    for lane in range(4):
        for x in range(256):
            for y in range(256):
                yield x << (8 * lane), y << (8 * lane), ACC[(x + y) % len(ACC)]
    # Select each of the four DP2A bytes with distinct values in the other half.
    for lane in range(4):
        for x in SHORT:
            for y in range(256):
                for acc in ACC:
                    a = x << (16 * (lane % 2))
                    b = (y << (8 * lane)) | (0xa5 << (8 * ((lane + 2) % 4)))
                    yield a, b, acc
    # Full-width fields and wrap in both directions.
    for x in BYTE:
        for y in BYTE:
            for acc in ACC:
                yield x * 0x01010101, y * 0x01010101, acc
    rng = random.Random(0x61d07)
    for _ in range(8192):
        yield tuple(rng.getrandbits(32) for _ in range(3))


def lanes(word, width, signed):
    return [int.from_bytes(word.to_bytes(4, "little")[i:i+width], "little", signed=signed)
            for i in range(0, 4, width)]


def reference(a, b, c):
    want = [0] * 6
    for i, signed in enumerate((True, False)):
        x, y = lanes(a, 1, signed), lanes(b, 1, signed)
        halves = lanes(a, 2, signed)
        want[i] = (c + sum(p * q for p, q in zip(x, y))) & MASK
        want[2+i] = (c + sum(p * q for p, q in zip(halves, y[:2]))) & MASK
        want[4+i] = (c + sum(p * q for p, q in zip(halves, y[2:]))) & MASK
    return tuple(want)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", nargs="?", type=Path)
    parser.add_argument("--write-input", type=Path)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    cases = list(inputs())
    data = b"".join(struct.pack("<3I", *case) for case in cases)
    if args.write_input:
        args.write_input.write_bytes(data)
    if not (args.binary or args.capture):
        return 0 if args.write_input else parser.error("specify a binary, capture or input output path")
    out = (args.capture.read_bytes() if args.capture else
           subprocess.run([args.binary.resolve()], input=data, capture_output=True, check=True).stdout)
    if len(out) != 24 * len(cases):
        sys.exit(f"Wrong output length {len(out)}")
    errors = [0] * 6
    for row, (args, got) in enumerate(zip(cases, struct.iter_unpack("<6I", out), strict=True)):
        for i, (actual, expected) in enumerate(zip(got, reference(*args), strict=True)):
            if actual != expected:
                if not any(errors):
                    print(f"row={row} inputs={args} column={i} actual={actual:08x} expected={expected:08x}")
                errors[i] += 1
    print(f"{len(cases)} input rows, {len(out)//4} output words, differences by overload {errors}")
    digest = sha256(out).hexdigest()
    print(f"SHA256 {digest}")
    return int(any(errors) or digest !=
               "54fab51977cae7abef745390d7f2c23942a74c2462c345d68ee4d981b95d033d")


if __name__ == "__main__":
    sys.exit(main())
