# SPDX-License-Identifier: Apache-2.0
"""All bit comparisons use the original bytes, including signaling NaNs."""
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import sys

COUNT = 1 << 17
IN = struct.Struct('<IIIIQ')
OUT = struct.Struct('<IIQIIQ')
NAMES = ('__float_as_int', '__saturatef', '__double_as_longlong',
         '__double2hiint', '__double2loint', '__hiloint2double')


def cases():
    # Every sign and exponent field, with endpoints, quiet and signaling
    # payloads and mixed mantissas. Split and join have independent sources.
    mask = (1 << 64) - 1
    for i in range(COUNT):
        z = ((i + 1) * 0x9e3779b97f4a7c15) & mask
        f = (i & 511) << 23
        d = (i & 4095) << 52
        for width in (23, 52):
            top = 1 << width
            choices = (0, 1, top - 1, top // 2, top // 2 - 1, top // 2 + 1)
            k = i >> (9 if width == 23 else 12)
            frac = choices[k] if k < len(choices) else z % top
            if width == 23:
                f |= frac
            else:
                d |= frac
        joined = ((z << 17) | (z >> 47)) & mask
        if i < 4096:
            joined = (i << 52) | (0 if i % 2 == 0 else 1)
        yield IN.pack(f, joined >> 32, joined & 0xffffffff, 0, d)


def expected(raw):
    # Numeric comparisons only for the clamp. NaNs are unordered and
    # -0.0 fails x > 0. No Python float round trip for bit copies.
    x, = struct.unpack_from('<f', raw)
    clamped = 0 if not x > 0 else (0x3f800000 if x >= 1 else int.from_bytes(raw[:4], 'little'))
    return OUT.unpack(raw[:4] + struct.pack('<I', clamped) + raw[16:24] +
                      raw[20:24] + raw[16:20] + raw[8:12] + raw[4:8])


def compare(data):
    if len(data) != COUNT * OUT.size:
        raise ValueError(f'expected {COUNT * OUT.size} bytes, got {len(data)}')
    errors = [0] * len(NAMES)
    hashes = [sha256() for _ in NAMES]
    for i, raw in enumerate(cases()):
        got = OUT.unpack_from(data, i * OUT.size)
        for j, (a, b) in enumerate(zip(got, expected(raw))):
            if a != b:
                if not errors[j]:
                    print(f'{NAMES[j]} row {i} input {raw.hex()} got {a:x} expected {b:x}')
                errors[j] += 1
            hashes[j].update(a.to_bytes(8 if j in (2, 5) else 4, 'little'))
    for name, n, h in zip(NAMES, errors, hashes):
        print(name, n, 'different of', COUNT, h.hexdigest())
    return int(any(errors))


if __name__ == '__main__':
    if sys.argv[1:] == ['--generate']:
        sys.stdout.buffer.write(b''.join(cases()))
    elif len(sys.argv) == 3 and sys.argv[1] == '--compare':
        sys.exit(compare(Path(sys.argv[2]).read_bytes()))
    elif len(sys.argv) == 2:
        sys.exit(compare(subprocess.check_output([sys.argv[1]], input=b''.join(cases()))))
    else:
        sys.exit('usage: check.py BINARY | --generate | --compare FILE')
