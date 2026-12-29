# SPDX-License-Identifier: Apache-2.0
"""Replay both host queries against the GB10 capture, including error state."""
import difflib
import hashlib
from pathlib import Path
import subprocess
import sys


def compare(expected, *args):
    actual = subprocess.check_output([sys.argv[1], *args], timeout=8)
    if actual != expected:
        diff = difflib.unified_diff(expected.decode().splitlines(True),
                                    actual.decode().splitlines(True),
                                    "GB10 reference", "CPU " + " ".join(args))
        raise SystemExit("".join(diff))


golden = Path(__file__).with_name("gb10.txt").read_bytes()
if hashlib.sha256(golden).hexdigest() != "08b1d48e1cb3f09a3bf0ae1102ec8588c44127f74b55ad1111444727d4e7d4de":
    raise SystemExit("GB10 block occupancy reference changed")
compare(golden)

# The second hardware run differed only at untouched outputs. Keep its
# digest so a constant -99 written on error cannot pass the comparison.
alternate = golden.replace(b" -99 ", b" 1234567 ")
if hashlib.sha256(alternate).hexdigest() != "d8798297d66b951e6524e64c8cc108b83c4ff88971f41e542b7c272097f66000":
    raise SystemExit("alternate GB10 reference changed")
compare(alternate, "--alternate")

# Lowering the block limit by one must turn exactly the positive counts
# for 1024 threads into zero, leaving status and last error unchanged.
fault = []
changed = 0
for row in golden.splitlines():
    fields = row.split()
    if fields[2] == b"1024" and int(fields[6]) > 0:
        fields[6] = b"0"
        changed += 1
    fault.append(b" ".join(fields) + b"\n")
if changed != 33:
    raise SystemExit("expected 33 positive counts at the block size limit")
compare(b"".join(fault), "--seed")
print(f"{len(fault)} calls matched GB10, {changed} off-by-one mismatches detected")
