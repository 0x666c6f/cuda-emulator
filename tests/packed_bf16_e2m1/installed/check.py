# SPDX-License-Identifier: Apache-2.0
"""Verify the installed consumers against the retained GB10 capture."""
from hashlib import sha256
import lzma
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ORACLE = runpy.run_path(str(HERE / "oracle.py"))


def run(executable, data, name):
    out = data / name
    subprocess.run([executable, str(data / "operands.bin"), str(out)], check=True, timeout=10)
    return out


def main(nominal, swapped):
    capture = lzma.decompress((HERE / "gb10.xz").read_bytes())
    if (len(capture) != (72251 + 256) * 4 or
            sha256(capture).hexdigest() != (HERE / "capture.sha256").read_text().strip()):
        raise SystemExit("Retained GB10 capture failed its integrity check")

    with tempfile.TemporaryDirectory() as work:
        data = Path(work) / "data"
        ORACLE["freeze"](data)
        golden = data / "expected.bin"
        if golden.read_bytes() != capture:
            raise SystemExit("The exact CPU oracle disagrees with the GB10 capture")
        nominal_output = run(nominal, data, "nominal.bin")
        ORACLE["compare"](data, nominal_output)
        swapped_output = run(swapped, data, "swapped.bin")
        ORACLE["compare"](data, swapped_output, swap=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
