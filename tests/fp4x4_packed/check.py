# SPDX-License-Identifier: Apache-2.0
"""Replay the CUDA 13.5 packed FP4 E2M1x4 class on a CPU, including swapped-lane controls."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

root = Path(__file__).resolve().parent
golden = json.loads((root / 'gb10.json').read_text())
count = 65536
codes_row = struct.Struct('<6H')
val_row = struct.Struct('<5I')


def replay(data):
    if len(data) != count * codes_row.size + count * val_row.size:
        raise ValueError('wrong packed4 capture length')
    if sha256(data).hexdigest() != golden['output_sha256']:
        raise ValueError('packed4 output differs from GB10')


def main():
    binary, cxx, emu = sys.argv[1:]
    for extra in ([], ['-DCUDA_EMU_ENABLE_VECTORS']):
        for flags in ([], ['-D__CUDA_NO_FP4_CONVERSIONS__'], ['-D__CUDA_NO_FP4_CONVERSION_OPERATORS__']):
            subprocess.run([cxx, '-std=c++17', '-fsyntax-only', '-I', emu, '-I', Path(emu) / 'include',
                            *extra, *flags, root / 'types.cpp'], check=True)
    inputs = subprocess.check_output([sys.executable, '-IB', root.parent / 'small_float/finite.py', '--generate'])
    if sha256(inputs).hexdigest() != golden['input_sha256']:
        raise ValueError('inputs differ from reference capture')
    data = subprocess.check_output([binary], input=inputs)
    replay(data)

    # 8 independent one-bit faults: 6 constructors + value-init + operator float4().
    base_val = count * codes_row.size
    for offset in [*(2 * k for k in range(6)), base_val, base_val + 4]:
        bad = bytearray(data)
        bad[offset] ^= 1
        try:
            replay(bad)
        except ValueError:
            continue
        raise ValueError(f'accepted a one-bit fault at byte {offset}')

    # Swapped-lane controls: for each of the 6 constructors, test both byte-swap ((x,y)<->(z,w))
    # and nibble-swap (x<->y, z<->w) on an asymmetric 4-lane row.
    for k in range(6):
        idx = next(
            i for i in range(count)
            if len({(struct.unpack_from('<H', data, 12 * i + 2 * k)[0] >> s) & 0xf for s in (0, 4, 8, 12)}) == 4
        )
        w = struct.unpack_from('<H', data, 12 * idx + 2 * k)[0]
        for label, swapped in [
            ('byte-swap', ((w & 0xff) << 8) | (w >> 8)),
            ('nibble-swap', ((w & 0x0f0f) << 4) | ((w & 0xf0f0) >> 4)),
        ]:
            bad = bytearray(data)
            struct.pack_into('<H', bad, 12 * idx + 2 * k, swapped)
            try:
                replay(bad)
            except ValueError:
                continue
            raise ValueError(f'accepted {label} in constructor {k}')

    # Swapped-lane controls on operator float4() using 4-distinct-nibble code 0x3210.
    pos = base_val + 0x3210 * val_row.size
    v = list(val_row.unpack_from(data, pos))
    for label, mutated in [
        ('xy-swap', [v[0], v[2], v[1], v[3], v[4]]),
        ('zw-swap', [v[0], v[1], v[2], v[4], v[3]]),
        ('pair-swap', [v[0], v[3], v[4], v[1], v[2]]),
    ]:
        bad = bytearray(data)
        val_row.pack_into(bad, pos, *mutated)
        try:
            replay(bad)
        except ValueError:
            continue
        raise ValueError(f'accepted {label} in operator float4()')

    print('65536 quad rows, 65536 packed encodings, 8 bit faults + 15 swapped-lane controls rejected')


if __name__ == '__main__':
    main()
