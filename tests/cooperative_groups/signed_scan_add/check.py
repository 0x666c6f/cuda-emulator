# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent oracle for signed 32-bit plus scans."""
import os
from pathlib import Path
import struct
import subprocess
import sys

LANES, CASES, WIDTHS, MASKS, WORDS = 32, 4, 6, 64, 5
DENSE = WIDTHS * CASES
BLOCKS = DENSE + MASKS
M = 0xFFFFFFFF
SPECIALS = (0x7FFFFFFF, -0x80000000, -1, 1, 0, 0x7FFFFFFE, -0x7FFFFFFF, 0x40000000,
            -0x40000000, 0x7FFFFFF0, -0x7FFFFFF0, 2, -2, 0x55555555, -0x55555556, 0x12345678)
ORDERS = ("ascending", "descending", "seeded:17")


def operand(test, t):
    case = test % CASES
    if case == 0:
        return SPECIALS[t % 16] & M
    if case == 1:
        return 0x7FFFFFFF
    if case == 2:
        return 0x80000000 if t & 1 else M
    return (((test + 1) * 0x9E3779B9) ^ (t * 0x85EBCA6B)) & M


def groups(block):
    if block < DENSE:
        size, test = 1 << (block // CASES), block % CASES
        return test, [list(range(i, i + size)) for i in range(0, LANES, size)]
    j = block - DENSE
    mask = M >> j if j < 32 else (0x9E3779B9 * (j + 1)) & M
    return j, [[t for t in range(LANES) if mask >> t & 1]]


def expected(fault):
    words = [0xA5A50000 + i for i in range(BLOCKS * LANES * WORDS)]
    changed = set()
    for block in range(BLOCKS):
        test, members = groups(block)
        for group in members:
            values = [operand(test, t) for t in group]
            used = [v ^ 1 if fault and r == 0 else v for r, v in enumerate(values)]
            for rank, t in enumerate(group):
                base = (block * LANES + t) * WORDS
                inc = sum(used[:rank + 1]) & M
                exc = sum(used[:rank]) & M
                words[base:base + WORDS] = [values[rank], rank, len(group), inc, exc]
                if fault:
                    changed.add(base + 3)
                    if rank:
                        changed.add(base + 4)
    return struct.pack(f"<{len(words)}I", *words), changed


def main(executable):
    here = Path(__file__).parent
    normal_ref, _ = expected(False)
    control_ref, changed = expected(True)
    if (here / "gb10.bin").read_bytes() != normal_ref:
        raise ValueError("GB10 capture differs from the independent oracle")
    if (here / "gb10-control.bin").read_bytes() != control_ref:
        raise ValueError("GB10 control capture differs from the faulted oracle")
    a = struct.unpack(f"<{len(normal_ref) // 4}I", normal_ref)
    b = struct.unpack(f"<{len(control_ref) // 4}I", control_ref)
    if {i for i, (x, y) in enumerate(zip(a, b)) if x != y} != changed:
        raise ValueError("control does not change exactly the faulted prefixes")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "fault"], env=env, timeout=30)
        if normal != normal_ref:
            raise ValueError(f"{order}: result differs from GB10")
        if control != control_ref:
            raise ValueError(f"{order}: faulted control differs from GB10")
        print(f"{order}: {len(normal)}-byte result and control match GB10; "
              f"the one-bit fault changes {len(changed)} prefix words")


if __name__ == "__main__":
    main(sys.argv[1])
