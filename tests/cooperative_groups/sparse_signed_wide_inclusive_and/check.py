# SPDX-License-Identifier: Apache-2.0
"""Replay signed coalesced AND and both GB10 control records."""
import argparse
from hashlib import sha256
from pathlib import Path
import struct
import subprocess

ROW = struct.Struct("<IIIIQ")
ACTIVE = (2, 7, 13, 22, 28, 31)
INPUTS = (
    0xF0FF00FF8000000F, 0xC0F0FFFFC000003F, 0x80F0F0FFC0000017,
    0x00F0F0FF40000013, 0x00F000FF00000011, 0x00F0000000000001,
)
CAPTURES = {
    "nominal": "gb10.bin",
    "physical-rank": "gb10-physical-rank.bin",
    "wrong-operator": "gb10-wrong-or.bin",
}


def expected(mode):
    rows = [
        [0x53170000 + lane, 0xBCDA0000 + lane, 0xFFFFFFFF, 0xFFFFFFFF, 0xD4A0000020000000 + lane]
        for lane in range(32)
    ]
    prefix = 0 if mode == "wrong-operator" else (1 << 64) - 1
    for rank, (lane, operand) in enumerate(zip(ACTIVE, INPUTS, strict=True)):
        if mode == "wrong-operator":
            prefix |= operand
        else:
            prefix &= operand
        rows[lane][2:] = [lane if mode == "physical-rank" else rank, len(ACTIVE), prefix]
    return b"".join(ROW.pack(*row) for row in rows)


def differences(nominal, control):
    return [
        (lane, field)
        for lane, (before, after) in enumerate(zip(ROW.iter_unpack(nominal), ROW.iter_unpack(control), strict=True))
        for field, (a, b) in enumerate(zip(before, after, strict=True))
        if a != b
    ]


def require(actual, reference, label):
    if actual != reference:
        raise ValueError(f"{label}: expected {sha256(reference).hexdigest()}, observed {sha256(actual).hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    executable = parser.parse_args().executable.resolve(strict=True)
    records = {}
    for mode, name in CAPTURES.items():
        native = Path(__file__).with_name(name).read_bytes()
        require(native, expected(mode), f"GB10 {mode} vs oracle")
        arguments = [] if mode == "nominal" else [mode]
        runtime = subprocess.check_output([executable, *arguments], timeout=30)
        require(runtime, native, f"CPU {mode} vs GB10")
        records[mode] = runtime
        print(f"{mode}: {len(runtime)} bytes match GB10, SHA-256 {sha256(runtime).hexdigest()}")
    nominal = records["nominal"]
    if differences(nominal, records["physical-rank"]) != [(lane, 2) for lane in ACTIVE]:
        raise AssertionError("physical-rank control must change only the six rank fields")
    if differences(nominal, records["wrong-operator"]) != [(lane, 4) for lane in ACTIVE[1:]]:
        raise AssertionError("wrong-operator control must change only five prefix fields")
    for mode in ("physical-rank", "wrong-operator"):
        try:
            require(records[mode], nominal, f"{mode} rejected")
        except ValueError as mismatch:
            print(mismatch)
        else:
            raise AssertionError(f"{mode} passed as nominal AND")
    for lane in ACTIVE:
        _, _, rank, size, prefix = ROW.unpack_from(nominal, lane * ROW.size)
        print(f"lane {lane}: compact rank {rank}/{size}, prefix {prefix:#018x}")
    print("Both controls preserve all 64 guard words and 26 inactive records.")


if __name__ == "__main__":
    main()
