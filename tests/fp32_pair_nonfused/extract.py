"""Extract only the operands and GB10 results for the eight nonfused operations."""
import hashlib
import lzma
from pathlib import Path
import sys

inputs, results, dest = map(Path, sys.argv[1:])
raw = inputs.read_bytes()
want = results.read_bytes()
assert len(raw) == 65536 * 24 and len(want) == 65536 * 96
xs = b"".join(raw[i:i + 16] for i in range(0, len(raw), 24))
ys = b"".join(want[i + 32:i + 96] for i in range(0, len(want), 96))
for name, data in (("inputs", xs), ("gb10", ys)):
    (dest / f"{name}.xz").write_bytes(lzma.compress(data))
    print(name, hashlib.sha256(data).hexdigest())
