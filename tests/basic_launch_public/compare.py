# SPDX-License-Identifier: Apache-2.0
import pathlib
import subprocess
import sys

UNSUPPORTED_SHAPES = {"single", "partial", "product-max", "z-max"}
OUTSIDE_SCOPE = {"attr-max", "attr-over", "optin-after", "optin-over"}

golden = pathlib.Path(__file__).with_name("gb10.txt").read_text().splitlines()
expected = []
for row in golden:
    name = row.split()[0]
    if name not in OUTSIDE_SCOPE:
        expected.append(f"{name} basic 801 801 801 0 0" if name in UNSUPPORTED_SHAPES else row)

mode = sys.argv[2:]
received = subprocess.check_output([sys.argv[1], *mode], text=True, timeout=15).splitlines()
if len(expected) != len(received):
    sys.exit(f"expected {len(expected)} rows, got {len(received)}")

differences = [(want, got) for want, got in zip(expected, received) if want != got]
if mode == ["--wrong-status"]:
    if differences != [("grid-x-zero basic 1 1 1 0 0", "grid-x-zero basic 9 1 1 0 0")]:
        sys.exit(f"wrong-status control produced unexpected differences: {differences}")
    print("Wrong launch status rejected at grid-x-zero.")
elif differences:
    sys.exit(f"launch trace mismatch: {differences}")
else:
    print("Matched 18 GB10 launch rows; verified four CPU scheduler refusals.")
