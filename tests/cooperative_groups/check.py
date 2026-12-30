# SPDX-License-Identifier: Apache-2.0
"""Replay the dense and divergent GB10 captures and reject invalid partitions."""
import hashlib
import itertools
import os
import signal
import struct
import subprocess
import sys

DENSE = 8 * 64 * (32 + 6 * 192) * 4
SPARSE = 192 * 32 * 44 * 4
EXPECTED = (
    "cf436f2a019fd1a061de360144543e856c377b63e78cd417fe37a26079147db9",
    "eb25b39f9dbc87f44c76646cb5842f13706286bb7ae23276d1202d80658f1143",
)


def digests(data):
    if len(data) != DENSE + SPARSE:
        raise ValueError(f"received {len(data)} bytes, expected {DENSE + SPARSE}")
    return tuple(hashlib.sha256(part).hexdigest() for part in (data[:DENSE], data[DENSE:]))


def check_ranks(data):
    # Check the mask generator and the hardware capture independently of
    # the emulator's skip/compact code. Include inactive output slots.
    sizes = set()
    for i in range(192):
        rows = [struct.unpack_from("<44I", data, DENSE + (32 * i + t) * 44 * 4) for t in range(32)]
        mask = rows[0][0]
        lanes = [t for t in range(32) if mask & (1 << t)]
        sizes.add(len(lanes))
        ballot = sum((t % 3 != 0) << j for j, t in enumerate(lanes))
        for t, row in enumerate(rows):
            if row[0] != mask:
                raise ValueError(f"mask disagreement at {i}, lane {t}")
            if t not in lanes:
                if any(row[1:]):
                    raise ValueError(f"inactive lane wrote at {i}, lane {t}")
                continue
            j = lanes.index(t)
            if (row[1], row[2], row[7], row[10]) != (len(lanes), j, ballot, lanes[(5*j+3) % len(lanes)]):
                raise ValueError(f"wrong group at {i}, lane {t}")
    if sizes != set(range(1, 33)):
        raise ValueError(f"missing active group sizes: {set(range(1, 33)) - sizes}")


def main(binary):
    blocks = ("ascending", "descending", "seeded:17")
    warps = ("ascending", "descending", "seeded:17", "interleaved:17", "interleaved:73")
    for n, (block, warp) in enumerate(itertools.product(blocks, warps)):
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=block, CUDA_EMU_WARP_ORDER=warp)
        data = subprocess.check_output([binary], env=env, timeout=20)
        got = digests(data)
        if got != EXPECTED:
            raise SystemExit(f"GB10 mismatch for {block}, {warp}: {got}")
        if n == 0:
            check_ranks(data)
            # Corrupt the first sparse group's ballot, keeping the byte count.
            bad = bytearray(data)
            bad[DENSE + 7 * 4] ^= 1
            if digests(bad) == EXPECTED:
                raise SystemExit("corrupt ballot passed")
    for width in (0, 3, 31, 64):
        result = subprocess.run([binary, str(width)], capture_output=True, timeout=10)
        if result.returncode != -signal.SIGABRT or b"tiled_partition requires a power of two" not in result.stderr:
            raise SystemExit(f"invalid tile width {width}: {result.returncode} {result.stderr!r}")
    print("GB10 parity for 15 schedules, rank oracle and rejection controls passed")


if __name__ == "__main__":
    main(sys.argv[1])
