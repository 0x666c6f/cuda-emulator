# SPDX-License-Identifier: Apache-2.0
"""Replay the captured table on CPU. An optional raw stream enables word-by-word checks."""
import hashlib
import lzma
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
steps = lzma.decompress((here / "gb10.xz").read_bytes())
if hashlib.sha256(steps).hexdigest() != "3f2b3e03d7d35b82dac2431818f08f886b6f02225456252e3092d607a558196f":
    raise ValueError("GB10 table data")
subprocess.run([sys.argv[1], here / "gb10.txt", *sys.argv[2:]], input=steps, check=True)
