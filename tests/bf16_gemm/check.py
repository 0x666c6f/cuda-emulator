"""Dense scalar reference in units of 1/128. No fragment or emulator code."""
from hashlib import sha256
import json
import os
import struct
import subprocess
import sys

M, N, K = 35, 29, 37
ROWS, COLS, DEPTH = 48, 32, 48
GUARD = 0xa5a5
SCHEDULES = [("ascending", "ascending"), ("descending", "descending"),
             ("seeded:2145", "interleaved:73")]


def bf16(q, scale):
    # Round the absolute numerator to eight significant bits by distance.
    if not q:
        return 0
    mag = abs(q)
    exponent = mag.bit_length() - 1
    sig, rem = divmod(mag << 7, 1 << exponent)
    if 2 * rem > 1 << exponent or (2 * rem == 1 << exponent and sig % 2):
        sig += 1
    return (0x8000 if q < 0 else 0) + ((126 + exponent - scale) << 7) + sig


def words(fmt, values):
    return struct.pack(f"<{len(values)}{fmt}", *values)


def fixture():
    # q/8, q/16, q/128 are exact. Physical padding is a finite nonzero poison.
    state = 2145

    def matrix(h, w, m, n, bound, scale):
        nonlocal state
        data = []
        for i in range(h):
            row = []
            for j in range(w):
                state = (1664525 * state + 1013904223) % 2**32
                row.append((state >> 8) % (2 * bound + 1) - bound if i < m and j < n else 113)
            data.append(row)
        raw = words("f", [q / (1 << scale) for row in data for q in row])
        return raw, [[q if i < m and j < n else 0 for j, q in enumerate(row)]
                     for i, row in enumerate(data)]

    xa, a = matrix(ROWS, DEPTH, M, K, 31, 3)
    xb, b = matrix(COLS, DEPTH, N, K, 29, 4)
    xc, c = matrix(ROWS, COLS, M, N, 127, 7)
    packed = words("H", [bf16(q, s) for mat, s in [(a, 3), (b, 4)] for row in mat for q in row])
    # At most 127 + 37*31*29 = 33390 units even before cancellation.
    # All products and every partial sum fit exactly in FP32.
    prefix = []
    for end in (16, 32, K):
        for i in range(ROWS):
            for j in range(COLS):
                prefix.append(c[i][j] + sum(a[i][k] * b[j][k] for k in range(end)))
    final = prefix[-ROWS * COLS:]
    store = [GUARD] * ((ROWS + 2) * (COLS + 4))
    ties = [0, 0]
    for i in range(M):
        for j in range(N):
            q = final[i * COLS + j]
            store[(i + 1) * (COLS + 4) + j + 2] = bf16(q, 7)
            step = 1 << max(0, abs(q).bit_length() - 8)
            if 2 * (abs(q) % step) == step:
                ties[(abs(q) // step) % 2] += 1
    if not all(ties) or store.count(GUARD) != len(store) - M * N:
        raise ValueError("fixture lost ties or guard distinction")
    return xa + xb + xc, (packed, words("f", [q / 128 for q in prefix]), words("H", store)), ties


def differences(expected, raw):
    if len(raw) != sum(map(len, expected)):
        raise ValueError(f"output length {len(raw)}")
    counts = []
    first = None
    start = 0
    for part, size in zip(expected, (2, 4, 2)):
        indices = [i for i in range(0, len(part), size)
                   if part[i:i+size] != raw[start+i:start+i+size]]
        if first is None and indices:
            first = start + indices[0]
        if size == 2 and start:
            guards = sum(part[i:i+2] == b"\xa5\xa5" for i in indices)
            counts.extend([len(indices) - guards, guards])
        else:
            counts.append(len(indices))
        start += len(part)
    return counts, first


def main(program):
    data, expected, ties = fixture()
    report = {"input": sha256(data).hexdigest(), "expected": sha256(b"".join(expected)).hexdigest(),
              "bytes": list(map(len, expected)), "ties_even_odd": ties, "runs": {}, "faults": {}}

    def run(mode, block, warp):
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=block, CUDA_EMU_WARP_ORDER=warp)
        p = subprocess.run([program, str(mode)], env=env, input=data, capture_output=True, timeout=10)
        if p.returncode or p.stderr:
            raise RuntimeError((mode, block, warp, p.returncode, p.stderr))
        return p.stdout

    for block, warp in SCHEDULES:
        raw = run(0, block, warp)
        counts, first = differences(expected, raw)
        if first is not None:
            raise ValueError((block, warp, counts, first, b"".join(expected)[first:first+4].hex(),
                              raw[first:first+4].hex()))
        report["runs"][block + "/" + warp] = sha256(raw).hexdigest()

    # Each fault must affect the intended region. A simultaneous K pair
    # reversal cancels in the dot product, so the input witness is essential.
    for mode, (name, pattern) in enumerate([
            ("B_lane", (1, 1, 1, 0)), ("A_half", (1, 1, 1, 0)), ("both_halves", (1, 0, 0, 0)),
            ("lost_carry", (0, 1, 1, 0)), ("K_padding", (1, 1, 1, 0)), ("D_half", (0, 0, 1, 0)),
            ("M_spill", (0, 0, 0, 1)), ("N_spill", (0, 0, 0, 1))], 1):
        diff, _ = differences(expected, run(mode, *SCHEDULES[-1]))
        if tuple(int(x > 0) for x in diff) != pattern:
            raise ValueError((name, diff, pattern))
        if mode in (7, 8) and diff[-1] != ((ROWS - M) * N if mode == 7 else M):
            raise ValueError((name, "wrong spill extent", diff))
        report["faults"][name] = diff
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
