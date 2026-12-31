# SPDX-License-Identifier: Apache-2.0
"""Check all same-lane reads across the warps of each tile."""
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys


def expected_rows():
    for width in (64, 128):
        for block in range(2):
            for thread in range(256):
                first = thread // width * width + thread % 32
                for phase in range(2):
                    for warp in range(width // 32):
                        source = first + warp * 32
                        tag = 0x60000000 | width << 20 | phase << 16 | block << 8 | source
                        yield (width, source // 32 != thread // 32, tag)


def verify(raw, stale=False):
    expected = list(expected_rows())
    actual = [value for value, in struct.iter_unpack("<I", raw)]
    if len(actual) != len(expected):
        raise ValueError(f"received {len(actual)} words, expected {len(expected)}")
    stale_widths = set()
    for i, (got, (width, cross_warp, want)) in enumerate(zip(actual, expected)):
        if got == want:
            continue
        if stale and cross_warp and got == 0xffffffff:
            stale_widths.add(width)
            continue
        raise ValueError(f"field {i}: got {got:08x}, expected {want:08x}")
    if stale and stale_widths != {64, 128}:
        raise ValueError(f"stale reads were not detected at both widths: {stale_widths}")
    return len(actual)


def read_capture():
    capture = Path(__file__).with_name("sibling-sync-gb10.bin").read_bytes()
    if hashlib.sha256(capture).hexdigest() != "372514de710845384ae5f1e2c0b23a1eb0499e955bcb36822cf6b17acef66882":
        raise ValueError("GB10 capture digest mismatch")
    verify(capture)
    return capture


def main(executable):
    capture = read_capture()
    for order in ("ascending", "descending", "seeded:17"):
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        ordered = subprocess.check_output([executable], env=env, timeout=30)
        stale = subprocess.check_output([executable, "stale"], env=env, timeout=30)
        count = verify(ordered)
        if ordered != capture:
            raise ValueError(f"{order}: synchronized records differ from GB10")
        verify(stale, stale=True)
        print(f"{order}: {count:,} synchronized fields and all {len(capture):,} GB10 bytes matched; stale cross-warp reads detected at both widths")


if __name__ == "__main__":
    main(sys.argv[1])
