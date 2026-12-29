# SPDX-License-Identifier: Apache-2.0
"""Optional GB10-only comparison of field controls outside the PTX operand domain."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
GOLD = json.loads((HERE / 'gb10.json').read_text())
MASK = (1 << 64) - 1


def stream(root, file, name, layout):
    data = (Path(root) / file).read_bytes()
    if hashlib.sha256(data).hexdigest() != GOLD['files'][name]['sha256']:
        raise SystemExit('unexpected input or result ' + file)
    return struct.iter_unpack(layout, data)


def fields(a, b, p, n):
    pos, width = min(p, 64), min(n, 64)
    mask = (1 << width) - 1
    signed = ((a if a < (1 << 63) else a - (1 << 64)) >> pos) & mask
    if width and signed >> (width - 1):
        signed |= ~mask
    return signed & MASK, (a >> pos) & mask, (((a & mask) << pos) | (b & ~(mask << pos))) & MASK


def main(valid, invalid):
    inputs = stream(invalid, 'fields.in', 'fields.in', '<QQ6I')
    bounded = stream(valid, 'fields.out', 'fields.out', '<109Q')
    unbounded = stream(invalid, 'fields.out', 'out_of_domain', '<97Q')
    count, diff = 0, Counter()
    for data, x, y in zip(inputs, bounded, unbounded):
        a, b, _, p, n, _, offset, _ = data
        for slot, guessed in zip((15, 18, 19), fields(a, b, p, n)):
            if y[slot] != guessed:
                raise SystemExit(('64-bit full register hypothesis failed', count, slot))
        # Column 83 deliberately uses a different rank for the extra native test.
        if y[83] != y[20]:
            raise SystemExit(('native and inline ranks disagree', count))
        if offset == 0x80000000:
            if y[83] != 0:
                raise SystemExit('nonzero INT_MIN result')
            diff['INT_MIN'] += 1
        for slot in (5, 8, 9, 15, 18, 19):
            if x[slot] != y[slot]:
                if (p | n) <= 255:
                    raise SystemExit('bounded discrepancy')
                diff[slot] += 1
        count += 1
    if count != 196608 or diff != Counter({15: 31288, 18: 31668, 19: 31764, 'INT_MIN': 5024}):
        raise SystemExit((count, diff))
    print(count, 'rows, signed extract, unsigned extract, insert and INT_MIN', dict(diff))


if __name__ == '__main__':
    main(*sys.argv[1:])
