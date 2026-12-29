# SPDX-License-Identifier: Apache-2.0
"""Replay CUDA 13.5 packed FP6 E3M2x4 and E2M3x4 classes on a CPU, including swapped-lane controls."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

root = Path(__file__).resolve().parent
golden = json.loads((root / 'gb10.json').read_text())
count = 65536
codes_row = struct.Struct('<6I')
val_row = struct.Struct('<5I')
half_size = count * codes_row.size + count * val_row.size


def replay(data):
    if len(data) != 2 * half_size:
        raise ValueError('wrong packed fp6x4 capture length')
    if sha256(data).hexdigest() != golden['output_sha256']:
        raise ValueError('packed fp6x4 output differs from GB10')


def check_controls_for_slice(data, slice_offset, fmt_label):
    # 8 independent one-bit faults: 6 constructors + value-init + operator float4().
    base_val = slice_offset + count * codes_row.size
    for offset in [*(slice_offset + 4 * k for k in range(6)), base_val, base_val + 4]:
        bad = bytearray(data)
        bad[offset] ^= 1
        try:
            replay(bad)
        except ValueError:
            continue
        raise ValueError(f'{fmt_label}: accepted a one-bit fault at byte {offset}')

    # Swapped-lane controls: for each of the 6 constructors, test both 16-bit half-swap ((x,y)<->(z,w))
    # and byte-swap within halves (x<->y, z<->w) on a 4-distinct-byte row.
    for k in range(6):
        idx = next(
            i for i in range(count)
            if len({(struct.unpack_from('<I', data, slice_offset + 24 * i + 4 * k)[0] >> s) & 0xff
                    for s in (0, 8, 16, 24)}) == 4
        )
        w = struct.unpack_from('<I', data, slice_offset + 24 * idx + 4 * k)[0]
        for label, swapped in [
            ('half-swap', ((w & 0xffff) << 16) | (w >> 16)),
            ('byte-swap', ((w & 0x00ff00ff) << 8) | ((w >> 8) & 0x00ff00ff)),
        ]:
            bad = bytearray(data)
            struct.pack_into('<I', bad, slice_offset + 24 * idx + 4 * k, swapped)
            try:
                replay(bad)
            except ValueError:
                continue
            raise ValueError(f'{fmt_label}: accepted {label} in constructor {k}')

    # Swapped-lane controls on operator float4() using a 4-distinct-lane row.
    w_idx = next(
        i for i in range(count)
        if len(set(val_row.unpack_from(data, base_val + i * val_row.size)[1:])) == 4
    )
    pos = base_val + w_idx * val_row.size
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
        raise ValueError(f'{fmt_label}: accepted {label} in operator float4()')


def main():
    binary, cxx, emu = sys.argv[1:]
    for extra in ([], ['-DCUDA_EMU_ENABLE_VECTORS']):
        for flags in ([], ['-D__CUDA_NO_FP6_CONVERSIONS__'], ['-D__CUDA_NO_FP6_CONVERSION_OPERATORS__']):
            subprocess.run([cxx, '-std=c++17', '-fsyntax-only', '-I', emu, '-I', Path(emu) / 'include',
                            *extra, *flags, root / 'types.cpp'], check=True)
    inputs = subprocess.check_output([sys.executable, '-IB', root.parent / 'small_float/narrow.py', '--generate'])
    if sha256(inputs).hexdigest() != golden['input_sha256']:
        raise ValueError('inputs differ from reference capture')
    data = subprocess.check_output([binary], input=inputs)
    replay(data)

    check_controls_for_slice(data, 0, '__nv_fp6x4_e3m2')
    check_controls_for_slice(data, half_size, '__nv_fp6x4_e2m3')
    print('2 formats x (65536 quad rows + 65536 packed4 encodings), 16 bit faults + 30 swapped-lane controls rejected')


if __name__ == '__main__':
    main()
