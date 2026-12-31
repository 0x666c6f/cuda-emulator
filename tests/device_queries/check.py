"""Replay the normalized GB10 record on a CPU-only build."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys


def compare(want, got):
    if got != want:
        for i, (a, b) in enumerate(zip(want.splitlines(True), got.splitlines(True)), 1):
            if a != b:
                raise ValueError(f"line {i}: expected {a[:90]!r}, got {b[:90]!r}")
        raise ValueError(f"expected {len(want)} bytes, got {len(got)}")


golden = Path(__file__).with_name("gb10.txt").read_bytes()
if sha256(golden).hexdigest() != "66d1697d154b6446a218bd8bd4a1faf665df30ae55fbd94727924e90c509759e":
    sys.exit("GB10 capture digest changed")
actual = subprocess.check_output([sys.argv[1]])
compare(golden, actual)
for original, wrong in [(b"attr 10 0 0 32 0\n", b"attr 10 0 0 33 0\n"),
                        (b"device -1 101 1\n", b"device -1 1 1\n"),
                        (b"maxGridSize 336", b"maxGridSize 332")]:
    try:
        compare(golden, actual.replace(original, wrong, 1))
    except ValueError:
        continue
    sys.exit(f"missed seeded fault in {original!r}")
print("GB10 property layout, normalized bytes, attribute sweep and errors agree. Detected 3/3 faults.")
