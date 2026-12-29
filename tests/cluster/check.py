# SPDX-License-Identifier: Apache-2.0
"""The cluster kernels in the emulator, in several orders, against the words of a GB10.

    python3 -IB tests/cluster/check.py REPLAY           compare with gb10.json
    python3 -IB tests/cluster/check.py --record OUTPUT  make gb10.json from an output of capture.cu"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile

GOLDEN = Path(__file__).resolve().parent / "gb10.json"
# Blocks at once, seed, order of the blocks, order of the warps.
ORDERS = [
    (12, 1, "ascending", "legacy"), (12, 2, "descending", "ascending"), (13, 3, "seeded:7", "descending"), (24, 4, "ascending", "interleaved:3"),
    (24, 5, "seeded:2026", "seeded:5"), (40, 6, "descending", "interleaved:9"), (64, 7, "seeded:1", "legacy"), (256, 8, "ascending", "seeded:8"),
]
WRONG, RIGHT = "exchange 6x1x1 by 3x1x1, 64 threads, the wrong block", "exchange 6x1x1 by 3x1x1, 64 threads"


def results(data):
    """{name: words as bytes}, of the file that kernels.h writes."""
    found, at = {}, 0
    while at < len(data):
        name, words = struct.unpack_from("<2I", data, at)
        at += 8
        key = data[at:at + name].decode()
        at += name
        if key in found or at + 4 * words > len(data) or not words:
            sys.exit(f"FAIL a damaged output at {key!r}")
        found[key] = data[at:at + 4 * words]
        at += 4 * words
    return found


def digests(found):
    return {name: [len(words) // 4, hashlib.sha256(words).hexdigest()] for name, words in found.items()}


def differences(golden, mine):
    return [name for name in sorted(golden.keys() | mine.keys()) if golden.get(name) != mine.get(name)]


def main():
    if sys.argv[1:2] == ["--record"]:
        GOLDEN.write_text(json.dumps(digests(results(Path(sys.argv[2]).read_bytes())), indent=0) + "\n")
        return
    golden = json.loads(GOLDEN.read_text())
    # A comparison that finds nothing wrong must be able to: each round read the memory of one block further, on the GB10 too.
    if golden[WRONG] == golden[RIGHT] or differences(golden, {**golden, RIGHT: golden[WRONG]}) != [RIGHT]:
        sys.exit("FAIL the words of the wrong block are not told from the right ones")

    def run(order):
        blocks, seed, block_order, warp_order = order
        with tempfile.TemporaryDirectory(prefix="cluster-") as temp:
            out = Path(temp) / "out"
            env = {**os.environ, "CUDA_EMU_BLOCK_ORDER": block_order, "CUDA_EMU_WARP_ORDER": warp_order}
            done = subprocess.run([sys.argv[1], out, str(blocks), str(seed)], env=env, capture_output=True, text=True, timeout=100)
            return done.stderr or (f"returned {done.returncode}" if done.returncode else differences(golden, digests(results(out.read_bytes()))))

    failed = False
    with ThreadPoolExecutor(4) as pool:
        for order, wrong in zip(ORDERS, pool.map(run, ORDERS)):
            if wrong:
                failed = True
                print("FAIL", *order, wrong)
    if failed:
        sys.exit(1)
    print(f"{len(golden)} launches, {sum(n for n, _ in golden.values())} words equal those of a GB10 in {len(ORDERS)} orders")


if __name__ == "__main__":
    main()
