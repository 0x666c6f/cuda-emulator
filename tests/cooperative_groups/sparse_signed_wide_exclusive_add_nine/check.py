# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIq")
ORDERS = ("ascending", "descending", "seeded:17")
LANES = (1, 4, 8, 11, 15, 19, 23, 27, 31)
OPERANDS = (
    0x400000003, -0x100000008, 0x200000004, -0x500000004, -0x200000002,
    0x10000000C, 0x300000001, -0x100000003, -0x200000005,
)
INACTIVE_VALUE = 0xD4A0000020000000 - (1 << 64)


def records(inclusive=False):
    active = {}
    prefix = 0
    for rank, (lane, operand) in enumerate(zip(LANES, OPERANDS, strict=True)):
        updated = prefix + operand
        active[lane] = rank, len(LANES), updated if inclusive else prefix
        prefix = updated
    return b"".join(
        ROW.pack(0x527A0000 + i, 0xB10C0000 + i,
                 *active.get(i, (0xFFFFFFFF, 0xFFFFFFFF, INACTIVE_VALUE + i)))
        for i in range(32)
    )


def require_match(actual, expected):
    if actual != expected:
        raise ValueError("exclusive prefix, lane mapping or guard mismatch")


def main(executable):
    fixture = Path(__file__).resolve().parent
    expected = (fixture / "gb10.bin").read_bytes()
    inclusive_reference = (fixture / "gb10-inclusive-control.bin").read_bytes()
    require_match(expected, records())
    if inclusive_reference != records(inclusive=True):
        raise ValueError("GB10 inclusive control differs from the signed reference")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "inclusive-control"], env=env, timeout=30)
        require_match(normal, expected)
        if control != inclusive_reference:
            raise ValueError(f"{order}: prefix, lane mapping or guard mismatch")
        pairs = zip(ROW.iter_unpack(normal), ROW.iter_unpack(control), strict=True)
        changed = tuple(i for i, (a, b) in enumerate(pairs) if a != b)
        if changed != LANES:
            raise ValueError(f"{order}: unexpected inclusive-control differences {changed}")
        for lane in LANES:
            prefix_offset = (lane + 1) * ROW.size - 8
            substituted = (normal[:prefix_offset] + control[prefix_offset:prefix_offset + 8]
                           + normal[prefix_offset + 8:])
            try:
                require_match(substituted, expected)
            except ValueError:
                continue
            raise AssertionError(f"{order}: accepted inclusive prefix in lane {lane}")
        print(f"{order}: both {len(normal)}-byte records match; all nine individual inclusive substitutions rejected; "
              "23 inactive rows and 64 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
