# SPDX-License-Identifier: Apache-2.0
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

trace = Path(__file__).with_name("launch.txt").read_bytes()
digest = "48a4e2b191933d6cca2d78e19b10a7d096ba3d6bf833d3470223b36cad78dab2"
if sha256(trace).hexdigest() != digest or len(trace.splitlines()) != 74:
    raise SystemExit("Full GB10 job 198 trace changed")
names = {b"product-max", b"block-product"}
expected = [row for row in trace.splitlines() if row.split()[0] in names]
if len(expected) != 6:
    raise SystemExit("Expected three rows for each measured boundary")
normal = subprocess.run([sys.argv[1]], capture_output=True, timeout=5, check=True)
if normal.stdout != b"\n".join(expected) + b"\n" or normal.stderr:
    raise SystemExit(f"Launch status trace mismatch: {normal.stdout!r} {normal.stderr!r}")
seed = subprocess.run([sys.argv[1], "--take-before-peek"], capture_output=True, timeout=5, check=True)
wrong = []
for row in expected:
    fields = row.split()
    if fields[0] == b"block-product":
        fields[3] = b"0"
    wrong.append(b" ".join(fields))
if seed.stdout != b"\n".join(wrong) + b"\n" or seed.stderr:
    raise SystemExit(f"Control must affect exactly the three rejection peeks: {seed.stdout!r}")
print("Matched six GB10 job 198 rows. Wrong-order control changed exactly the three rejection peeks.")
