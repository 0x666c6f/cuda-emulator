"""Run nominal and split-substitution binaries against retained GB10 words."""
from pathlib import Path
import subprocess
import sys
import tempfile

source, fmt, nominal, mutant = sys.argv[1:]
comparator = Path(__file__).resolve().with_name("compare.py")
counts = {"half": (6096, 8541), "bf16": (4541, 5436)}
with tempfile.TemporaryDirectory(prefix="fmad-explicit-") as directory:
    for binary, split in ((nominal, False), (mutant, True)):
        output = Path(directory) / "output.bin"
        with output.open("wb") as stream:
            subprocess.run([binary], stdout=stream, timeout=15, check=True)
        result = subprocess.run([sys.executable, "-IB", str(comparator), source, fmt, str(output)],
                                text=True, capture_output=True, timeout=30)
        scalar, packed = counts[fmt] if split else (0, 0)
        expected = f"{fmt}: mismatches scalar={scalar} packed={packed} split-oracle=0"
        if result.returncode != int(split) or result.stdout.strip() != expected:
            raise SystemExit(f"{expected}\n{result.stdout}{result.stderr}")
        print(expected, "(injected split)" if split else "(explicit fused)")
