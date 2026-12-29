"""Compare each captured word and each independent arithmetic prediction."""
import argparse
import lzma
from hashlib import sha256
from pathlib import Path
import struct
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("format", choices=("half", "bf16"))
parser.add_argument("words", type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.source.resolve() / "tests/half"))
import rules

if args.format == "bf16":
    rules.bf16()
golden = dict((name, digest) for digest, name in
              (line.split() for line in (args.source / f"tests/half/golden_{args.format}.txt").read_text().splitlines()))
blocks = []
for name in ("__hfma", "__hfma2"):
    capture = lzma.decompress(Path(__file__).with_name(f"{args.format}-{name}.gb10.xz").read_bytes())
    if len(capture) != 65536 * 8 or sha256(capture).hexdigest() != golden[name]:
        sys.exit(f"Invalid capture for {args.format} {name}")
    blocks.append(struct.unpack("<65536Q", capture))
raw = args.words.read_bytes()
if len(raw) != 65536 * 24:
    sys.exit("Unexpected CPU output length")
mismatches = [0, 0]
wrong_split = 0
for index, row in enumerate(struct.iter_unpack("<12H", raw)):
    a, ah, b, bh, c, ch, scalar, lo, hi, scalar_split, split_lo, split_hi = row
    exact = [rules.one("fma", *ops) for ops in ((a, b, c), (ah, bh, ch))]
    if (exact[0], exact[0] | exact[1] << 16) != (blocks[0][index], blocks[1][index]):
        sys.exit(f"Independent oracle differs from the GB10 at row {index}")
    split = [rules.one("add_rn", rules.one("mul_rn", x, y, 0), z, 0)
             for x, y, z in ((a, b, c), (ah, bh, ch))]
    wrong_split += (scalar_split, split_lo, split_hi) != (split[0], *split)
    mismatches[0] += scalar != blocks[0][index]
    mismatches[1] += (lo | hi << 16) != blocks[1][index]
print(f"{args.format}: mismatches scalar={mismatches[0]} packed={mismatches[1]} split-oracle={wrong_split}")
sys.exit(int(any(mismatches) or wrong_split != 0))
