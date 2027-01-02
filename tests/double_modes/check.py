# SPDX-License-Identifier: Apache-2.0
"""Check CUDA's rounding-mode functions against raw GB10 words and exact fractions."""
from hashlib import sha256
from pathlib import Path
import lzma
import struct
import subprocess
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'rounding'))
import rules

ops = 'dadd dmul dsub fma double2int double2uint double2ll double2ull ll2double ull2double int2double uint2double float2double'.split()
calls = [(op, mode) for mode in ('rn', 'rz', 'ru', 'rd') for op in ops]
calls += [(op, 'rz' if op.startswith('double') else 'rn') for op in ops if op != 'fma']


def reference(op, mode, row):
    if op != 'float2double':
        result = rules.answer(f'__{op}_{mode}', (row[:4], row[4:7], row[7]))
        return 0xfff8000000000000 if result == rules.NAN else result
    x = row[0]
    value = rules.value(x, 32)
    if value == rules.NAN:
        return (x >> 31 << 63) | 0x7ff8000000000000 | ((x & 0x7fffff) << 29)
    return rules.end(value, x >> 31, 64, mode)


def main():
    data = subprocess.check_output([sys.argv[1]], timeout=45)
    inputs = subprocess.check_output([sys.argv[1], 'inputs'], timeout=45)
    if len(data) != 65536 * 512 or len(inputs) != 65536 * 48:
        raise ValueError('wrong sample count')
    if data[:4096*512] != lzma.decompress((here / 'edges.xz').read_bytes()):
        raise ValueError('different from raw GB10 edge cases')
    if sha256(data).hexdigest() != '8df0cb60964ad973fea16ceeffd2c0a5bff3348270d3328c6e2cc96fa9de2fee':
        raise ValueError('different from GB10 results')
    # The first 64 rows cover every signed edge. Keep samples of every generator branch.
    rows = list(range(64)) + list(range(64, 65536, 127))
    for i in rows:
        row = struct.unpack_from('<4I4Q', inputs, i * 48)
        actual = struct.unpack_from('<64Q', data, i * 512)
        for k, (op, mode) in enumerate(calls):
            word = reference(op, mode, row)
            if actual[k] != word:
                raise ValueError(f'row {i} {op} {mode}: {actual[k]:016x} vs {word:016x}')
    print(f'4194304 words matched GB10 digest and {len(rows)*64} matched the exact reference')


if __name__ == '__main__':
    main()
