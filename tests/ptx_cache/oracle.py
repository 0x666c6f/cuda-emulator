# SPDX-License-Identifier: Apache-2.0
"""Check every result byte, including register extensions and the untouched tail."""
import collections
import hashlib
from pathlib import Path
import runpy
import sys

CASES = list(runpy.run_path(str(Path(__file__).with_name('generate.py')))['variants']())
ROWS = 2048
BYTES = 48


def verify(directory, native):
    x = (directory / 'cache.in').read_bytes()
    y = (directory / 'cache.out').read_bytes()
    z = (directory / 'native.out').read_bytes() if native else None
    if len(x) != BYTES * ROWS or len(y) != len(CASES) * len(x) or (native and len(z) != len(y)):
        sys.exit('bad input or output size')
    if any(len(set(x[k::BYTES])) != 256 for k in range(16)):
        sys.exit('missing byte pattern')
    failed = collections.Counter()
    records = 0
    blank = bytes([0xa5]) * BYTES
    for op, (name, ty, inst, constraint) in enumerate(CASES):
        field = inst.split('.')[-1]
        width = int(field[1:]) // 8
        n = int(inst.split('.v')[1][0]) if '.v' in inst else 1
        size = n * width
        for row in range(ROWS):
            addr = BYTES * ((row * 17 + 3 * op) % ROWS)
            out = BYTES * (op * ROWS + row)
            payload = x[addr:addr+size]
            plain = payload + blank[size:]
            expected = plain
            if name.startswith('ld'):
                reg = payload
                size_reg = dict(h=2, r=4, f=4, l=8, d=8)[constraint]
                if size_reg > width:
                    signed = field.startswith('s')
                    reg = b''.join(int.from_bytes(payload[i:i+width], 'little', signed=signed).to_bytes(
                        size_reg, 'little', signed=signed) for i in range(0, len(payload), width))
                expected = plain[:16] + reg + blank[16+len(reg):]
            for label, obs, ref in [('ptx', y[out:out+BYTES], expected),
                                    ('cuda', z[out:out+BYTES] if native else plain, plain)]:
                if obs != ref:
                    fault = (inst, ty, constraint, label)
                    if not failed[fault]:
                        print(fault, row, 'observed', obs.hex(), 'expected', ref.hex())
                    failed[fault] += 1
            records += 1
    print(len(CASES), 'variants', len(set(c[2] for c in CASES)), 'opcodes', records, 'records',
          len(y), 'bytes', hashlib.sha256(y).hexdigest())
    if failed:
        sys.exit(f'{sum(failed.values())} mismatches in {len(failed)} cases')
    print('raw PTX, guards, expanded registers' + (' and CUDA intrinsics' if native else '') + ' agree')


if __name__ == '__main__':
    verify(Path(sys.argv[1]), '--native' in sys.argv)
