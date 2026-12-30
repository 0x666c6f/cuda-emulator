# SPDX-License-Identifier: Apache-2.0
"""Replay the retained CUDA 13.5 GB10 integer MMA outputs."""
from hashlib import sha256
import lzma
from pathlib import Path
import runpy
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ORACLE = runpy.run_path(str(HERE.parent / "check.py"))
FORMS = {
    "u4s4": (4, 26112, 16640, "32073197c5c06347f25d369c69584ecae3f15fc468d6fe51a6af4dffe95d0bcd"),
    "u8s8": (8, 75264, 41600, "b7c3eff9a514ad2a728bc3ad63cbdefdf56b4aa706c8eb26701a3d9ef9c8abd4"),
}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def main(executable, form):
    require(sys.byteorder == "little", "The captured fragment layout is little-endian")
    bits, count, fault_count, digest = FORMS[form]
    inputs = bytearray()
    signed, unsigned = [], []
    for tile in ORACLE["tiles"](bits):
        inputs.extend(ORACLE["scatter"](bits, *tile))
        signed.extend(ORACLE["gather"](*tile))
        unsigned.extend(ORACLE["faulty"]("B unsigned", bits, *tile))

    capture = lzma.decompress((HERE / f"{form}.gb10.xz").read_bytes())
    require(len(capture) == 4 * count and sha256(capture).hexdigest() == digest,
            f"{form}: retained capture failed integrity check")
    device = struct.unpack(f"<{count}i", capture)
    require(tuple(signed) == device, f"{form}: dense signed reference differs from GB10")
    faults = sum(a != b for a, b in zip(device, unsigned))
    require(len(unsigned) == count and faults == fault_count,
            f"{form}: expected {fault_count} unsigned-B mismatches, got {faults}")

    run = subprocess.run([executable, "run", form, str(count // 128)],
                         input=inputs, capture_output=True, check=True, timeout=20)
    require(len(run.stdout) == len(capture), f"{form}: short or excess consumer output")
    actual = struct.unpack(f"<{count}i", run.stdout)
    for index, (expected, observed) in enumerate(zip(device, actual)):
        require(expected == observed,
                f"{form}: word {index} expected {expected:#010x}, got {observed:#010x}")
    print(f"{form}: {count} words matched GB10, rejected unsigned B in {faults} words")


if __name__ == "__main__":
    main(*sys.argv[1:])
