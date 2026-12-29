# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess
import sys

expected = Path(__file__).with_name("gb10.txt").read_bytes()
normal = subprocess.check_output([sys.argv[1]], timeout=5)
if normal != expected:
    raise SystemExit(f"Job 320 replay mismatch\n{normal.decode()}")
wrong_order = subprocess.check_output([sys.argv[2]], timeout=5)
rows = expected.splitlines(keepends=True)
rows[6], rows[7] = (
    rows[7].replace(b"A.next", b"A.top", 1),
    rows[6].replace(b"A.top", b"A.next", 1),
)
if wrong_order == normal or wrong_order != b"".join(rows):
    raise SystemExit(f"Expected FIFO to change exactly A.top and A.next\n{wrong_order.decode()}")
print("Matched all 12 job 320 rows. FIFO changed exactly the two nested pops.")
