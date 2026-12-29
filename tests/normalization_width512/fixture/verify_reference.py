"""Recompute the exact reference with only the installed files available."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent

with tempfile.TemporaryDirectory(prefix="width512-exact-") as work:
    result = subprocess.run([sys.executable, "-EB", str(HERE / "freeze.py")],
                            cwd=work, capture_output=True, check=True, timeout=30)
    for name in ("inputs.bin", "expect.bin"):
        if (Path(work) / name).read_bytes() != (HERE / name).read_bytes():
            raise SystemExit(f"Regenerated {name} differs from the installed reference")
    print("The installed exact-fraction oracle regenerated both frozen files byte for byte")
    for line in result.stdout.decode().splitlines():
        if line.startswith("Order control"):
            print(line)
