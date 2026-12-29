# SPDX-License-Identifier: Apache-2.0
"""Replay the GB10 scalar FP8 E8M0 capture on a CPU, including wrong-rounding controls."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

root = Path(__file__).resolve().parent
golden = json.loads((root / 'gb10.json').read_text())
count = 65536
code_count = 256
row = struct.Struct('<18Q')


def replay(data):
    if len(data) != 12 * count + code_count * row.size:
        raise ValueError('wrong scalar capture length')
    # Plain char is unsigned on the reference machine. On signed-char
    # targets, verify it against signed char before comparing the rest.
    signed = row.unpack_from(data, 12 * count)[17]
    if signed not in (0, 1):
        raise ValueError('bad char signedness')
    stream = bytearray(data)
    for code in range(code_count):
        pos = 12 * count + code * row.size
        v = row.unpack_from(data, pos)
        if v[17] != signed or v[16] != v[6 if signed else 11]:
            raise ValueError(f'plain char mismatch for FP8 E8M0 code {code}')
        if signed:
            struct.pack_into('<QQ', stream, pos + 16 * 8, v[11], 0)
    if sha256(stream).hexdigest() != golden['output_sha256']:
        raise ValueError('scalar output differs from GB10')


def main():
    binary, specials, cxx, emu = sys.argv[1:]
    for flags in ([], ['-D__CUDA_NO_FP8_CONVERSIONS__'], ['-D__CUDA_NO_FP8_CONVERSION_OPERATORS__']):
        subprocess.run([cxx, '-std=c++17', '-fsyntax-only', '-I', emu, '-I', Path(emu) / 'include',
                        *flags, root / 'types.cpp'], check=True)
    inputs = subprocess.check_output([sys.executable, '-IB', root.parent / 'small_float/narrow.py', '--generate'])
    if sha256(inputs).hexdigest() != golden['input_sha256']:
        raise ValueError('inputs differ from the GB10 capture')
    data = subprocess.check_output([binary], input=inputs)
    replay(data)

    # One independent one-bit fault per constructor and conversion result (29 faults).
    for offset in [*range(12), *(12 * count + 8 * n for n in range(17))]:
        bad = bytearray(data)
        bad[offset] ^= 1
        try:
            replay(bad)
        except ValueError:
            continue
        raise ValueError(f'accepted a one-bit fault at byte {offset}')

    # Wrong-rounding control: on integer boundary row i=1 (2^24+1 / 2^53+1), cudaRoundPosInf
    # rounds UP above the power of two; decrementing to the cudaRoundZero result must fail.
    for col in (5, 6, 7, 9, 10, 11):
        off = 12 * 1 + col
        bad = bytearray(data)
        bad[off] = (bad[off] - 1) & 0xff
        try:
            replay(bad)
        except ValueError:
            continue
        raise ValueError(f'accepted wrong-rounding (cudaRoundZero) code in column {col}')

    lines = subprocess.check_output([specials], text=True).splitlines()
    if [list(map(int, line.split())) for line in lines] != golden['fp32_runs']:
        raise ValueError('FP32 special values differ from reference')
    print('65536 constructor rows, 256 encodings, 33554432 FP32 specials, 29 bit faults + 6 wrong-rounding controls rejected')


if __name__ == '__main__':
    main()
