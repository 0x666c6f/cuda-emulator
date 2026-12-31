# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<IIIIq")
ORDERS = ("ascending", "descending", "seeded:17")
LANES = (2, 9, 18, 31)
OPERANDS = (0x7FFFFFFEFFFFFFFF, 0x80000000, 0x80000000, -0x100000002)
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
    if ROW.unpack_from(expected, 31 * ROW.size)[2:] != (3, 4, 0x7FFFFFFFFFFFFFFF):
        raise ValueError("lane 31 must reach INT64_MAX at compact rank three")
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.check_output([executable], env=env, timeout=30)
        control = subprocess.check_output([executable, "inclusive-control"], env=env, timeout=30)
        require_match(normal, expected)
        if control != inclusive_reference:
            raise ValueError(f"{order}: prefix, lane mapping or guard mismatch")
        for lane in LANES:
            offset = lane * ROW.size + 16
            substituted = normal[:offset] + control[offset:offset + 8] + normal[offset + 8:]
            try:
                require_match(substituted, expected)
            except ValueError:
                continue
            raise AssertionError(f"{order}: inclusive substitution accepted at lane {lane}")
        pairs = zip(ROW.iter_unpack(normal), ROW.iter_unpack(control), strict=True)
        changed = tuple(i for i, (a, b) in enumerate(pairs) if a != b)
        if changed != LANES:
            raise ValueError(f"{order}: unexpected inclusive-control differences {changed}")
        print(f"{order}: both {len(normal)}-byte records match; all four inclusive substitutions rejected separately; "
              "28 inactive rows and 64 guards intact")


if __name__ == "__main__":
    main(sys.argv[1])
