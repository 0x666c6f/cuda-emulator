"""Replay the exact GB10 transcript. No golden values are passed to the validator."""
import difflib
import hashlib
from pathlib import Path
import subprocess
import sys


golden = Path(__file__).with_name("launch.txt").read_bytes()
if hashlib.sha256(golden).hexdigest() != "48a4e2b191933d6cca2d78e19b10a7d096ba3d6bf833d3470223b36cad78dab2":
    sys.exit("GB10 launch capture digest changed")


def check(actual):
    if actual != golden:
        diff = difflib.unified_diff(golden.decode().splitlines(), actual.decode().splitlines(),
                                    "GB10", "CPU", lineterm="")
        raise ValueError("\n".join(diff))


actual = subprocess.check_output([sys.argv[1]])
check(actual)
# Increase only the default shared-memory limit by one byte. All three
# observations of smem-over must now be wrong, with no collateral changes.
bad = subprocess.check_output([sys.argv[1], "--seed-extra-byte"])
try:
    check(bad)
except ValueError:
    expected_fault = golden
    for path in (b"syntax", b"basic", b"extended"):
        prefix = b"smem-over " + path
        expected_fault = expected_fault.replace(prefix + b" 1 1 1 0 0\n", prefix + b" 0 0 0 0 0\n")
    if bad != expected_fault:
        sys.exit("seeded fault did not change exactly the three smem-over rows")
else:
    sys.exit("accepted the seeded one-byte error")
print("GB10: 24 configurations x 3 paths + 2 attribute writes match. One-byte error caught on all paths.")
