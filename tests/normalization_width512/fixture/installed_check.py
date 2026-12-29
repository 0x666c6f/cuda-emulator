"""Verify clean installed results and exercise the nominal comparator's fault detection."""
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from freeze import cases

HERE = Path(__file__).resolve().parent
RECORD = struct.Struct("<1037I")


def verify(path):
    return subprocess.run([sys.executable, "-B", "compare.py", str(path)], cwd=HERE,
                          capture_output=True, text=True)


def main():
    binary, arm = sys.argv[1:]
    raw = (HERE / "inputs.bin").read_bytes()
    hardware = (HERE / "gb10.bin").read_bytes()
    assert sha256(hardware).hexdigest() == "7b95f4779db5fb196ceb0ad4dafcb763a89723a8cc10ed979660796d2be41052"
    actual = subprocess.run([binary], input=raw, capture_output=True, timeout=15, check=True).stdout
    assert len(actual) == len(hardware) == 3 * len(cases) * RECORD.size
    with tempfile.TemporaryDirectory(prefix="width512-replay-") as directory:
        path = Path(directory) / "trace.bin"
        path.write_bytes(actual)
        verified = verify(path)
        assert verified.returncode == 0, verified.stderr
        assert actual == hardware, "installed trace differs from retained GB10 job 454"
        if arm == "nominal":
            print(verified.stdout, end="")
            print("All 34,221 trace words matched retained GB10 job 454")
            return

        rows = list(RECORD.iter_unpack(actual))
        n = len(cases)
        expected = {f"{layout}_{q:08x}" for layout in ("masked", "upper")
                    for q in (0x3e8858cd, 0x3e8858dc)}
        caught = set()
        for i, ((name, _), good, wrong) in enumerate(zip(cases, rows[:n], rows[n:2*n])):
            if good[:8] == wrong[:8] or good[8:] != wrong[8:]:
                continue
            assert name in expected and good[8:13] == (0x409646f4, 0x3c164b26, 0x3dc4269d, 0x41270e1c, 0x41270e1c)
            offset = i * RECORD.size
            path.write_bytes(actual[:offset] + RECORD.pack(*wrong) + actual[offset + RECORD.size:])
            rejected = verify(path)
            assert rejected.returncode == 1 and f"order 0 case {name} field 0:" in rejected.stderr, rejected
            print(rejected.stderr.strip())
            caught.add(name)
        assert caught == expected, caught
        print("Rejected all four partial-only substitutions with identical root factors and BF16 words")


if __name__ == "__main__":
    main()
