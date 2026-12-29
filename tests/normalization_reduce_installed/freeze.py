"""Extract and independently verify the acceptance subset of the original CPU traces."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
import sys

from oracle import generate, replay_bytes, trace

here = Path(__file__).resolve().parent
source = Path(sys.argv[1])
digests = {name: digest for digest, name in
           (line.split() for line in (source / "traces.sha256").read_text().splitlines())}
with (source / "changes.csv").open(newline="") as file:
    witnesses = list(csv.DictReader(file))
manifest = {}
for width in (256, 512, 1024, 2048):
    ids = sorted({0, 1, 4095} | {int(row["row"]) for row in witnesses if int(row["width"]) == width})
    values = list(generate(width, ids))
    manifest[width] = ids
    for mode in (0, 1):
        name = f"{width}-{mode}.raw"
        retained = (source / name).read_bytes()
        if sha256(retained).hexdigest() != digests[name]:
            raise ValueError(f"{name}: retained trace digest mismatch")
        expected = [trace(row, mode, False) for row in values]
        for index, (fp32, bf16) in zip(ids, expected):
            begin = index * 1040
            before_warp_words = fp32[:256] + fp32[264:]
            bf_begin = 4096 * 1040 + index * width * 2
            if (pack("<260I", *before_warp_words) != retained[begin:begin + 1040] or
                pack(f"<{width}H", *bf16) != retained[bf_begin:bf_begin + width * 2]):
                raise ValueError(f"{name}: independently computed row {index} differs")
        (here / f"{width}-{mode}.bin").write_bytes(replay_bytes(expected, width))
(here / "rows.json").write_text(json.dumps(manifest, indent=2) + "\n")
