# SPDX-License-Identifier: Apache-2.0
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

raw = (Path(__file__).resolve().parent.parent / "cluster_occupancy" / "gb10.txt").read_bytes()
digest = "3d038a7786ecfb57ede06adeb4eb7f8171e0b1d90f14767ab6eba290145343f2"
if sha256(raw).hexdigest() != digest:
    raise SystemExit("Job 210 trace changed")
rows = raw.splitlines(keepends=True)
expected = [row for row in rows if row.startswith((
    b"case portable width=8 mode=-1 threads=32 grid=16 smem=0 ",
    b"case portable width=9 mode=-1 threads=32 grid=18 smem=0 ",
))]
control = [row for row in rows if row.startswith(b"case portable width=4 mode=-1 threads=32 grid=8 smem=0 ")]
if len(expected) != 2 or len(control) != 1:
    raise SystemExit("Expected the two portable boundary rows and the width-4 control row")
wrong_active = next(field for field in control[0].split() if field.startswith(b"active="))
if wrong_active != b"active=0,0,24":
    raise SystemExit("Unexpected width-4 reference")

normal = subprocess.run([sys.argv[1]], capture_output=True, timeout=5, check=True)
if normal.stdout != b"".join(expected) or normal.stderr:
    raise SystemExit(f"Portable width-8/9 occupancy mismatch: {normal.stdout!r} {normal.stderr!r}")
seed = subprocess.run([sys.argv[1], "--wrong-width"], capture_output=True, timeout=5, check=True)
if seed.stdout != expected[0].replace(b"active=0,0,12", wrong_active) + expected[1] or seed.stderr:
    raise SystemExit(f"Wrong-width control must change only the width-8 active count: {seed.stdout!r}")
if seed.stdout == normal.stdout:
    raise SystemExit("Wrong width escaped detection")
print("Matched both job 210 portable boundary rows. Wrong width changed active clusters from 12 to 24.")
