"""Verify direct and translated RSQ as raw register words."""
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    binary, arm = sys.argv[1:]
    raw = (HERE / "rsq.bin").read_bytes()
    assert sha256(raw).hexdigest() == (HERE / "rsq.sha256").read_text().strip()
    rows = list(struct.iter_unpack("<2I", raw))
    assert {x >> 23 for x, _ in rows} == set(range(512))
    assert all(a[0] < b[0] for a, b in zip(rows, rows[1:]))
    words = dict(rows)
    assert words[0] == 0x7f800000 and words[0x80000000] == 0xff800000
    assert words[1] == words[0] and words[0x80000001] == words[0x80000000]
    data = b"".join(struct.pack("<I", word) for word, _ in rows)
    out = subprocess.run([binary, arm], input=data, capture_output=True, check=True, timeout=15).stdout
    assert len(out) == len(raw)
    differences = []
    for (word, want), got in zip(rows, struct.iter_unpack("<2I", out)):
        for path, actual in zip(("helper", "PTX"), got):
            if actual != want:
                differences.append((path, word, want, actual))
    if arm == "wrong-output":
        assert differences == [("PTX", 0x80000000, 0xff800000, 0x7f800000)], differences[:5]
        print("Rejected one PTX output: input -0, GB10 ff800000, CPU 7f800000")
    else:
        assert not differences, differences[:5]
        print(f"Matched {len(rows)} GB10 words per route ({len(rows)*2} comparisons)")


if __name__ == "__main__":
    main()
