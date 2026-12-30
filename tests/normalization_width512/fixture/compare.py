"""Check the frozen records, including cases with numerically hidden order errors."""
from hashlib import sha256
from pathlib import Path
import struct
import sys

from freeze import cases


def main():
    for line in Path("SHA256SUMS").read_text().splitlines():
        expected, file = line.split()
        assert sha256(Path(file).read_bytes()).hexdigest() == expected
    raw = Path("expect.bin").read_bytes()
    actual = Path(sys.argv[1]).read_bytes()
    parser = struct.Struct("<1037I")
    if len(actual) != len(raw) or len(raw) != 3 * len(cases) * parser.size:
        sys.exit("Wrong capture length")
    observed = list(parser.iter_unpack(actual))
    expected = list(parser.iter_unpack(raw))
    for i, (got, want) in enumerate(zip(observed, expected)):
        if got == want:
            continue
        j = next(j for j, (a, b) in enumerate(zip(got, want)) if a != b)
        sys.exit(f"order {i // len(cases)} case {cases[i % len(cases)][0]} "
                 f"field {j}: expected {want[j]:08x}, got {got[j]:08x}")
    n = len(cases)
    hidden = sum(a[:8] != b[:8] and a[8:] == b[8:] for a,b in zip(observed[:n], observed[n:2*n]))
    assert hidden == 4
    print(f"{len(observed)} traces: {8*len(observed)} warp partials and "
          f"{2*len(observed)} root factors match exactly")
    print(f"{1024*len(observed)} BF16 words matched. {hidden} errors visible only in warp partials.")


if __name__ == "__main__":
    main()
