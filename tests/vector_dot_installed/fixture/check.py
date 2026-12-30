# SPDX-License-Identifier: Apache-2.0
"""Replay every retained raw GB10 dot-product word with an installed consumer."""
from hashlib import sha256
import lzma
from pathlib import Path
import runpy
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
suite = runpy.run_path(str(HERE / "reference.py"))
LABELS = ("signed dp4a", "unsigned dp4a", "signed dp2a_lo",
          "unsigned dp2a_lo", "signed dp2a_hi", "unsigned dp2a_hi")
CONTROLS = {
    "wrong-sign": [236958, 0, 0, 0, 0, 0],
    "wrong-half": [0, 0, 0, 0, 0, 181082],
    "wrong-byte": [0, 0, 0, 0, 181138, 181138],
}


def main():
    binary = Path(sys.argv[1]).resolve()
    arm = sys.argv[2] if len(sys.argv) > 2 else "nominal"
    cases = list(suite["inputs"]())
    data = b"".join(struct.pack("<3I", *case) for case in cases)
    capture = lzma.decompress((HERE / "job343.xz").read_bytes())
    assert len(cases) == 320764
    assert sha256(data).hexdigest() == "a83b5f2bdb7d44aa37b82ef2b8ad33e2bf7f2876eef33fe5418045b95d2aee95"
    assert sha256(capture).hexdigest() == "54fab51977cae7abef745390d7f2c23942a74c2462c345d68ee4d981b95d033d"
    actual = subprocess.run([binary], input=data, capture_output=True, check=True, timeout=15).stdout
    assert len(actual) == len(capture) == len(cases) * 24
    counts = [0] * 6
    first = None
    for i, (case, expected, got) in enumerate(zip(
            cases, struct.iter_unpack("<6I", capture), struct.iter_unpack("<6I", actual), strict=True)):
        if arm == "nominal":
            assert expected == suite["reference"](*case), (i, case, expected)
        for col, (a, b) in enumerate(zip(got, expected, strict=True)):
            if a != b:
                counts[col] += 1
                if first is None:
                    first = f"row {i} {LABELS[col]} CPU {a:08x}, GB10 {b:08x}"
    print(f"{arm}: checked {len(actual)//4} words, mismatches {counts}", flush=True)
    if first:
        print(first, flush=True)
    return int(counts != ([0]*6 if arm == "nominal" else CONTROLS[arm]))


if __name__ == "__main__":
    sys.exit(main())
