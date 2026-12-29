# SPDX-License-Identifier: Apache-2.0
"""Replay the complete GB10 transcript. The CPU probe never reads it."""
import difflib
import hashlib
from pathlib import Path
import re
import subprocess
import sys


def replay(expected, *args):
    actual = subprocess.check_output([sys.argv[1], *args], timeout=8)
    if actual != expected:
        diff = difflib.unified_diff(expected.decode().splitlines(True),
                                    actual.decode().splitlines(True),
                                    "expected", "CPU " + " ".join(args))
        raise SystemExit("".join(diff))


golden = Path(__file__).with_name("gb10.txt").read_bytes()
if hashlib.sha256(golden).hexdigest() != "3d038a7786ecfb57ede06adeb4eb7f8171e0b1d90f14767ab6eba290145343f2":
    raise SystemExit("GB10 cluster capture changed")
replay(golden)

# A rejected call must preserve caller storage, not write the captured -99.
alternate, count = re.subn(rb"(potential=(?:1,1|912,912),)-99", rb"\g<1>12345", golden)
alternate, other = re.subn(rb"(active=(?:1,1|912,912),)-99", rb"\g<1>-777", alternate)
if count != 67 or other != 67:
    raise SystemExit("expected 67 rejected pairs of occupancy queries")
replay(alternate, "--alternate-outputs")

# Reducing the placement limit to 11 must break exactly the accepted width-12
# rows. The potential size, invalid modes and every other byte must agree.
fault, changes = re.subn(
    rb"(case allowed width=12 mode=-[12] [^\n]+ active=0,0,)[48] launch=0,0 ",
    rb"\g<1>0 launch=912,912 ", golden)
if changes != 8:
    raise SystemExit("expected eight width-12 controls")
replay(fault, "--seed-width")
print("208 GB10 cases matched, 134 outputs preserved, eight width-12 faults detected")
