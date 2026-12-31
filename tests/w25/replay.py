# SPDX-License-Identifier: Apache-2.0
"""Generate the synthetic W25 inputs shared by the CPU and CUDA replays."""
import hashlib
import lzma
import subprocess
import sys
from pathlib import Path
from struct import pack

expected = {
    48289: '24ecfdfa23dad92a01eda3607a5d6b4e3f1b1d1533f32848fcdd93222f34d01b',
    53174: '0a0fde737e414da7919dca1172e5741d73b9e88caa44f5c5ea5c265a77f41efe',
}


def synthetic(seed):
    mask = (1 << 64) - 1
    def draw():
        nonlocal seed
        seed = (seed + 0x9E3779B97F4A7C15) & mask
        x = seed
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return x ^ (x >> 31)

    def below(n):
        return ((draw() >> 32) * n) >> 32

    data = bytearray()
    for _ in range(2):
        for rows, cols in [(1024, 256), (256, 1024)]:
            scales = bytearray()
            for row in range(rows):
                for block in range(cols // 16):
                    code = [below(4) for _ in range(16)]
                    for j in (0, 1, 8, 9):
                        data.append(sum(code[j + 2 * t] << (2 * t) for t in range(4)))
                for group in range(cols // 64):
                    exp = 9 + below(3) if rows == 1024 else 14 + below(4)
                    scales.extend(pack('<H', (exp << 10) | below(1024)))
            data.extend(scales)
    signs = draw()
    for _ in range(5 * 256):
        data.extend(pack('<e', 0 if below(3) else (draw() >> 11) * 2.0**-50 - 4))
    by = [[], []]
    for row in range(5):
        e = below(2)
        if below(9):
            by[e].append((row, (0.25, 0.5, 1.0, 0.75)[below(4)]))
    fields = [b'\xe7'*4] * (7+3*69)
    experts = [e for e in (1, 0) if by[e]]
    fields[0] = pack('<i', len(experts))
    n = 0
    for i, e in enumerate(experts):
        fields[1+i] = pack('<i', e)
        fields[4+i] = pack('<i', len(by[e]))
        for row, w in by[e]:
            fields[7+n], fields[76+n], fields[145+n] = pack('<i', row), pack('<i', 0), pack('<f', w)
            n += 1
    return bytes(data) + b''.join(fields) + pack('<Q', signs)



def routed(frame, n):
    return frame[:2048*n] + frame[10240:10240+1024*n]


def changes(a, b, step):
    return sum(a[i:i+step] != b[i:i+step] for i in range(0, len(a), step))


def check():
    data = lzma.decompress(Path(__file__).with_suffix('.xz').read_bytes())
    if len(data) != 165756 or hashlib.sha256(data).hexdigest() != '523c384a606995d80b15489f01137ea5d7705c85bbaa970414ab780eeac1b609':
        raise ValueError('damaged W25 measurements')
    control = sys.argv[2:] == ["--separate-default"]
    if sys.argv[2:] and not control:
        raise ValueError("unknown replay option")
    size = 15360
    table = data[:6133 * 12]
    device = data[len(table):]
    command = [sys.argv[1], *sys.argv[2:]]
    hidden_words = output_words = hidden_differences = output_differences = 0
    for j, (seed, n, counts) in enumerate([(48289, 4, (3, 468)), (53174, 5, (6, 872))]):
        case = synthetic(seed)
        if hashlib.sha256(case).hexdigest() != expected[seed]:
            raise ValueError('wrong W25 input')
        out = subprocess.run(command, input=table + case, stdout=subprocess.PIPE,
                             check=True, timeout=60).stdout
        if len(out) != 2 * size:
            raise ValueError('wrong replay length')
        first, separate = routed(out[:size], n), routed(out[size:], n)
        default, fused, expected_separate = [
            routed(device[(3*j+k)*size:(3*j+k+1)*size], n) for k in range(3)
        ]
        if default != fused or separate != expected_separate:
            raise ValueError(f'GB10 mode mismatch for seed {seed}')
        h = 2048 * n
        if control:
            if first != expected_separate:
                raise ValueError(f'wrong control result for seed {seed}')
            diff = (changes(first[:h], default[:h], 2), changes(first[h:], default[h:], 4))
            if diff != counts:
                raise ValueError(f'wrong control mismatch count for seed {seed}: {diff}')
            hidden_differences += diff[0]
            output_differences += diff[1]
        else:
            if first != default or first != fused:
                raise ValueError(f'GB10 fused/default mismatch for seed {seed}')
            if (changes(first[:h], separate[:h], 2), changes(first[h:], separate[h:], 4)) != counts:
                raise ValueError('lost the rounding control')
            hidden_words += 3 * h // 2
            output_words += 3 * (len(first) - h) // 4
    if control:
        print(f"Rejected split rounding in the default path: {hidden_differences} hidden words, "
              f"{output_differences} output words")
    else:
        print(f"Matched {hidden_words} hidden and {output_words} output GB10 words")


if __name__ == '__main__':
    check()
