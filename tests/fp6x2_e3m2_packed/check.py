# SPDX-License-Identifier: Apache-2.0
"""Replay the CUDA 13.5 packed FP6 E3M2x2 class on a CPU, including swapped-lane controls."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

root = Path(__file__).resolve().parent
golden = json.loads((root / 'gb10.json').read_text())
count = 65536
codes_row = struct.Struct('<4H')
val_row = struct.Struct('<5I')


def replay(data):
    if len(data) != count * codes_row.size + count * val_row.size:
        raise ValueError('wrong packed capture length')
    if sha256(data).hexdigest() != golden['output_sha256']:
        raise ValueError('packed output differs from GB10')


def main():
    binary, cxx, emu = sys.argv[1:]
    for flags in ([], ['-D__CUDA_NO_FP6_CONVERSIONS__'], ['-D__CUDA_NO_FP6_CONVERSION_OPERATORS__']):
        subprocess.run([cxx, '-std=c++17', '-fsyntax-only', '-I', emu, '-I', Path(emu) / 'include',
                        *flags, root / 'types.cpp'], check=True)
    inputs = subprocess.check_output([sys.executable, '-IB', root.parent / 'small_float/finite.py', '--generate'])
    if sha256(inputs).hexdigest() != golden['input_sha256']:
        raise ValueError('inputs differ from reference capture')
    data = subprocess.check_output([binary], input=inputs)
    replay(data)

    # 8 independent one-bit faults: 4 constructors + value-init + 3 conversion operators.
    base_val = count * codes_row.size
    for offset in [*(2 * k for k in range(4)), *(base_val + 4 * n for n in range(4))]:
        bad = bytearray(data)
        bad[offset] ^= 1
        try:
            replay(bad)
        except ValueError:
            continue
        raise ValueError(f'accepted a one-bit fault at byte {offset}')

    # Swapped-lane controls: swap low/high bytes in each constructor (on an asymmetric row)
    # and swap .x/.y in each widening conversion operator (on asymmetric canonical pair 0x0502).
    for k in range(4):
        idx = next(
            i for i in range(count)
            if (struct.unpack_from('<H', data, 8 * i + 2 * k)[0] & 0xff) !=
               (struct.unpack_from('<H', data, 8 * i + 2 * k)[0] >> 8)
        )
        w = struct.unpack_from('<H', data, 8 * idx + 2 * k)[0]
        bad = bytearray(data)
        struct.pack_into('<H', bad, 8 * idx + 2 * k, ((w & 0xff) << 8) | (w >> 8))
        try:
            replay(bad)
        except ValueError:
            continue
        raise ValueError(f'accepted swapped lanes in constructor {k}')

    pos = base_val + 0x0502 * val_row.size
    v = list(val_row.unpack_from(data, pos))
    for label, mutated in [
        ('half2', [v[0], ((v[1] & 0xffff) << 16) | (v[1] >> 16), v[2], v[3], v[4]]),
        ('bf16x2', [v[0], v[1], ((v[2] & 0xffff) << 16) | (v[2] >> 16), v[3], v[4]]),
        ('float2', [v[0], v[1], v[2], v[4], v[3]]),
    ]:
        bad = bytearray(data)
        val_row.pack_into(bad, pos, *mutated)
        try:
            replay(bad)
        except ValueError:
            continue
        raise ValueError(f'accepted swapped lanes in operator {label}')

    print('65536 pair rows, 65536 packed words (4096 valid pairs), 8 bit faults + 7 swapped-lane controls rejected')


if __name__ == '__main__':
    main()
