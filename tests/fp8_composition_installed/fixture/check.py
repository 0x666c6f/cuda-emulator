"""Replay R0633-I and substitute its real common-K control into the nominal case."""
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def main():
    binary, arm = sys.argv[1:]
    capture = HERE / "gb10.txt"
    raw = capture.read_bytes()
    assert sha256(raw).hexdigest() == "d34b55e7a0bf763726c10e41434ffd3d3f423fe9e3a445bf7684c4cb3300b25b"
    assert sha256((HERE / "inputs.h").read_bytes()).hexdigest() == (
        "54ddb57fa61f0c375912d4d6984b5d5670016f6bd1022974300d191c3c55e238"
    )
    if arm == "nominal":
        subprocess.run([binary, capture], check=True, timeout=10)
        subprocess.run([sys.executable, "-IB", HERE / "oracle.py", capture], check=True, timeout=10)
        return

    assert arm == "common-k"
    records = raw.splitlines(keepends=True)
    assert len(records) == 192
    nominal = [bytes.fromhex(line.decode()) for line in records[:32]]
    exchanged = [bytes.fromhex(line.decode()) for line in records[160:192]]
    delta_a = sum(x != y for a, b in zip(nominal, exchanged) for x, y in zip(a[:16], b[:16]))
    delta_b = sum(x != y for a, b in zip(nominal, exchanged) for x, y in zip(a[16:24], b[16:24]))
    assert (delta_a, delta_b) == (512, 256)
    assert all(a[24:] == b[24:] for a,b in zip(nominal, exchanged))
    records[:32] = records[160:192]
    with tempfile.TemporaryDirectory(prefix="composition-replay-") as directory:
        mutated = Path(directory) / "common-k.txt"
        mutated.write_bytes(b"".join(records))
        result = subprocess.run([binary, mutated], capture_output=True, text=True, timeout=10)
    assert result.returncode == 1, result.stdout + result.stderr
    counts = dict(re.findall(r"^([ABD]) words=\d+ raw_errors=(\d+)", result.stdout, re.M))
    assert counts == {"A": "128", "B": "64", "D": "0"}, result.stdout
    print(result.stderr, end="")
    print("Common K exchange rejected: 768 changed fragment bytes (192 words), 0 changed final words")


if __name__ == "__main__":
    main()
