# SPDX-License-Identifier: Apache-2.0
"""Compare every call, output and peek against the unmodified GB10 trace."""
import difflib
import hashlib
from pathlib import Path
import subprocess
import sys


def probe(*args):
    return subprocess.check_output([sys.argv[1], *args], timeout=10)


golden = Path(__file__).with_name("gb10.txt").read_bytes()
if hashlib.sha256(golden).hexdigest() != "edee4b6d885172c155421d83144acb2fe844737b1194a3d1b4d8d9bfa347c62b":
    raise SystemExit("GB10 two-thread capture changed")
actual = probe()
if actual != golden:
    raise SystemExit("".join(difflib.unified_diff(
        golden.decode().splitlines(True), actual.decode().splitlines(True), "GB10", "CPU")))

# Run the same host threads with only the storage duration changed. Check
# cross-thread leakage and clearing, not just any difference or a crash.
reference = golden.splitlines()
fault = probe("--shared").splitlines()
if len(fault) != len(reference):
    raise SystemExit("incomplete shared-slot replay")
changed = []
for i, (expected, observed) in enumerate(zip(reference, fault)):
    if expected.split()[:4] != observed.split()[:4]:
        raise SystemExit(f"shared-slot schedule changed at step {i}")
    if expected != observed:
        changed.append(i)
if len(changed) != 17 or fault[1] != b"01 B peek 0 101 -99 101 101" or fault[9] != b"09 B peek 0 0 -99 0 0":
    raise SystemExit(f"expected shared-slot leakage and cross-thread clearing, got changes at {changed}")
print(f"{len(reference)} steps match GB10, shared slot detected at {len(changed)} steps")
