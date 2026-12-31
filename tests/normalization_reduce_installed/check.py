"""Check the installed executor, the retained CPU trace and an exact oracle."""
import json
from pathlib import Path
import subprocess
import sys

from oracle import generate, input_bytes, replay_bytes, trace

here = Path(__file__).resolve().parent
exe = sys.argv[1]
manifest = json.loads((here / "rows.json").read_text())
wrong_rows = masked_rows = lane_count = warp_count = out_count = 0
for key, ids in manifest.items():
    width = int(key)
    rows = list(generate(width, ids))
    raw = input_bytes(rows)
    nominal_outputs = []
    for mode in (0, 1):
        nominal = [trace(row, mode, False) for row in rows]
        reversed_order = [trace(row, mode, True) for row in rows]
        for order, expected in (("forward", nominal), ("reverse", reversed_order)):
            replay = subprocess.run([exe, key, str(len(ids)), str(mode), order],
                                    input=raw, stdout=subprocess.PIPE, check=True, timeout=30)
            want = replay_bytes(expected, width)
            if replay.stdout != want:
                raise ValueError(f"width {width}, fused {mode}, {order}: exact trace mismatch")
            if order == "forward" and replay.stdout != (here / f"{width}-{mode}.bin").read_bytes():
                raise ValueError(f"width {width}, fused {mode}: retained trace mismatch")
        nominal_outputs.append([output for _, output in nominal])
        for (fp32, output), (reverse_fp32, reverse_output) in zip(nominal, reversed_order):
            if fp32[:264] != reverse_fp32[:264]:
                raise ValueError("the block-order control changed a lane or warp partial")
            wrong_rows += fp32[264] != reverse_fp32[264]
            masked_rows += fp32[264] != reverse_fp32[264] and output == reverse_output
        lane_count += 256 * len(ids)
        warp_count += 8 * len(ids)
        out_count += width * len(ids)
    changes = sum(a != b for left, right in zip(*nominal_outputs) for a, b in zip(left, right))
    if changes != {256: 0, 512: 3, 1024: 6, 2048: 9}[width]:
        raise ValueError(f"lost an original contraction witness at width {width}")
if (wrong_rows, masked_rows) != (32, 16):
    raise ValueError(f"reverse order detection changed: {wrong_rows} block sums, {masked_rows} with unchanged BF16")
print(f"Matched {lane_count} FP32 lane sums, {warp_count} warp partials and {out_count} BF16 words")
print(f"Rejected reverse block order in {wrong_rows} traces, {masked_rows} with unchanged BF16")
