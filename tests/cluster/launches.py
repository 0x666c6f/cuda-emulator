# SPDX-License-Identifier: Apache-2.0
"""Which launches with clusters run, and with which error the others are refused, against a GB10.

    python3 -IB tests/cluster/launches.py PROBE             compare with launches.txt
    python3 -IB tests/cluster/launches.py --record CAPTURE  make launches.txt from the capture of cluster_occupancy"""

from itertools import zip_longest
from pathlib import Path
import re
import subprocess
import sys

GOLDEN = Path(__file__).resolve().parent / "launches.txt"
HEAD = """# Launches of an empty kernel on a GB10, CUDA 13.5 with driver 580.196.07, 2026-12-29. From the capture with SHA-256
# 3d038a7786ecfb57ede06adeb4eb7f8171e0b1d90f14767ab6eba290145343f2. The kernel (fixed: it has __cluster_dims__(2, 1, 1), allowed: with
# cudaFuncAttributeNonPortableClusterSizeAllowed), the cluster's x (-1: no attribute), the mode (attribute 17, -1: no attribute,
# -2: the default scheduling policy, attribute 5, in its place), the threads of a block, the blocks, the bytes of shared memory, the status.
"""
# The kernel has no limit of 48 KiB here that cudaFuncSetAttribute could raise: docs/CUDA_SCOPE.md.
RUNS_HERE = {"portable 2 -1 32 4 49153 1", "allowed 2 -1 32 4 49153 1"}


def main():
    if sys.argv[1] == "--record":
        cases = re.findall(r"^case (\S+) width=(\S+) mode=(\S+) threads=(\d+) grid=(\d+) smem=(\d+) .* launch=(\d+),\7 sync=0$", Path(sys.argv[2]).read_text(), re.M)
        GOLDEN.write_text(HEAD + "".join(" ".join(case) + "\n" for case in cases))
        return
    lines = [line for line in GOLDEN.read_text().splitlines() if not line.startswith("#")]
    refused = [line for line in lines if int(line.split()[2]) >= 0 and line.endswith(" 1")]
    if (len(lines), len(refused)) != (208, 36) or not RUNS_HERE <= set(lines):
        sys.exit("FAIL launches.txt is not the capture")
    # The kernel with __cluster_dims__ does not compile here.
    golden = [line for line in lines if not line.startswith("fixed")]  # and fixed-after
    want = [line[:-1] + "0" if line in RUNS_HERE else line for line in golden]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    said = done.stdout.splitlines()
    mine = [line for line in said if not line.startswith("#")]
    wrong = [f"FAIL {here}, and on the GB10 {there}" for here, there in zip_longest(mine, want) if here != there]
    if done.returncode or done.stderr or wrong:
        print(*wrong, *(line for line in said if line.startswith("#")), done.stderr, sep="\n")
        sys.exit(1)
    count = {status: sum(line.endswith(" " + status) for line in golden) for status in ("0", "912")}
    print(f"{len(golden) - len(RUNS_HERE)} of {len(golden)} launches as on a GB10: {count['0']} run, {len(refused)} are refused for the mode and {count['912']} for the size or the grid. "
          f"The other {len(RUNS_HERE)}, with more than 48 KiB, run here alone")


if __name__ == "__main__":
    main()
