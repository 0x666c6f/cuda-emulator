"""One logical product, two independent physical layouts and seven addressing faults."""
from hashlib import sha256
import json
import os
import struct
import subprocess
import sys

M, N, K, CAP = 23, 19, 27, 2048
# Pitch, number of whole skipped rows, number of skipped elements.
LAYOUTS = [((33, 1, 4), (37, 2, 5), (29, 1, 5), (31, 2, 7), (36, 1, 4)),
           ((43, 2, 5), (41, 1, 6), (39, 2, 8), (35, 1, 3), (42, 2, 10))]
FAULTS = ("clean", "tight_B", "transposed_B", "zero_base_B", "tight_A", "tight_C", "tight_FP32", "tight_BF16")
ORDERS = [("ascending", "ascending"), ("descending", "descending"), ("seeded:2200", "interleaved:19")]


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def bf16(value):
    # Every value is exact in FP32. Split into adjacent BF16 codes and
    # select the closest one, breaking midpoint ties by the retained bit.
    bits, = struct.unpack("<I", struct.pack("<f", value))
    code, rem = divmod(bits, 65536)
    return code + int(rem > 32768 or (rem == 32768 and code % 2))


def embed(matrix, view, padding):
    pitch, rows, cols = view
    width = len(matrix[0])
    require(cols + width <= pitch and (rows + len(matrix)) * pitch <= CAP, view)
    parent = [padding] * CAP
    for i, row in enumerate(matrix, rows):
        start = i * pitch + cols
        parent[start:start + width] = row
    return parent


def data():
    state = 2200

    def draw(bound):
        nonlocal state
        state = (state * 1664525 + 1013904223) % 2**32
        return (state >> 9) % (2 * bound + 1) - bound

    return [[[draw(limit) for _ in range(cols)] for _ in range(rows)]
            for rows, cols, limit in [(M, K, 31), (K, N, 29), (M, N, 503)]]


def scalar(a, b, c):
    # In 1/128 units including poisoned reads, at most 503+27*101*113
    # units can accumulate in any order. No FP32 rounding is needed.
    columns = list(zip(*b))
    return [[c[i][j] + sum(x * y for x, y in zip(row, column))
             for j, column in enumerate(columns)] for i, row in enumerate(a)]


def check_fp32(a, b, c, exact):
    fp = struct.Struct("<f")
    for i, row in enumerate(a):
        for j in range(N):
            acc = c[i][j] / 128
            for k, x in enumerate(row):
                acc, = fp.unpack(fp.pack(acc + (x / 8) * (b[k][j] / 16)))
            require(acc == exact[i][j] / 128, (i, j, acc, exact[i][j]))


def pack(code, values):
    return struct.pack(f"<{CAP}{code}", *values)


def project(sums, fp, bf):
    words = [[struct.unpack("<I", struct.pack("<f", q/128))[0] for q in row] for row in sums]
    halves = [[bf16(q/128) for q in row] for row in sums]
    return pack("I", embed(words, fp, 0xa5a5a5a5)) + pack("H", embed(halves, bf, 0xa5a5))


def fixture(layout):
    av, bv, cv, fp, bf = layout
    a, b, c = data()
    ap, bp, cp = embed(a, av, 101), embed(b, bv, -113), embed(c, cv, 501)
    raw = (pack("H", [bf16(q/8) for q in ap]) + pack("H", [bf16(q/16) for q in bp]) +
           pack("f", [q/128 for q in cp]))
    sums = scalar(a, b, c)
    check_fp32(a, b, c, sums)
    ref = project(sums, fp, bf)
    # Independently predict two errors by reinterpreting physical B.
    pitch, rows, cols = bv
    tail = bp[rows * pitch + cols:]
    tight = [tail[k*N:(k+1)*N] for k in range(K)]
    transposed = list(zip(*(tail[j*pitch:j*pitch+K] for j in range(N))))
    no_base = [bp[k*pitch:k*pitch+N] for k in range(K)]
    wrong = [scalar(a, bad, c) for bad in (tight, transposed, no_base)]
    witness = next((i, j, sums[i][j], wrong[0][i][j], wrong[1][i][j])
                   for i in range(M) for j in range(N)
                   if len({sums[i][j], wrong[0][i][j], wrong[1][i][j]}) == 3)

    def compact(parent, view, width):
        ld, r, col = view
        start = r * ld + col
        return [parent[t:t+width] for t in range(start, start + M * width, width)]

    wrong.append(scalar(compact(ap, av, K), b, c))
    wrong.append(scalar(a, b, compact(cp, cv, N)))
    predictions = [project(w, fp, bf) for w in wrong]
    # A bad destination stride preserves the original pointer to element (0, 0).
    def misstore(view, stride, size, offset):
        ld, r, col = view
        start = offset + size * (r * ld + col)
        buf = bytearray(ref)
        buf[offset:offset+size*CAP] = b"\xa5" * (size * CAP)
        for i in range(M):
            src = start + size * i * ld
            dst = start + size * i * stride
            buf[dst:dst+N*size] = ref[src:src+N*size]
        return bytes(buf)

    predictions += [misstore(fp, N, 4, 0), misstore(bf, N+1, 2, 8192)]
    require(len({ref, *predictions}) == len(FAULTS), "ambiguous addressing controls")
    return raw, ref, predictions, witness


def diff(ref, out):
    counts = [0, 0, 0, 0]  # FP32 live, FP32 guard, BF16 live, BF16 guard
    for start, size, index in [(0, 4, 0), (8192, 2, 2)]:
        for i in range(start, start + size * CAP, size):
            if out[i:i+size] != ref[i:i+size]:
                counts[index + (ref[i:i+size] == b"\xa5" * size)] += 1
    return counts


def main(program):
    reports = []
    for case, layout in enumerate(LAYOUTS):
        raw, ref, predictions, witness = fixture(layout)
        report = {"input": sha256(raw).hexdigest(), "expected": sha256(ref).hexdigest(),
                  "witness_128ths": witness, "schedules": [], "faults": {}}

        def run(mode, block, warp):
            env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=block, CUDA_EMU_WARP_ORDER=warp)
            p = subprocess.run([program, str(case), str(mode)], input=raw, env=env,
                               timeout=10, capture_output=True)
            require(p.returncode == 0 and not p.stderr and len(p.stdout) == len(ref),
                    (case, mode, p.returncode, p.stderr, len(p.stdout)))
            return p.stdout

        for order in ORDERS:
            out = run(0, *order)
            require(out == ref, (case, order, diff(ref, out)))
            report["schedules"].append(sha256(out).hexdigest())
        for mode, name in enumerate(FAULTS[1:], 1):
            out = run(mode, *ORDERS[-1])
            counts = diff(ref, out)
            require(out == predictions[mode-1], (case, name, "wrong error signature", counts))
            want = (1, 0, 1, 0) if mode < 6 else (1, 1, 0, 0) if mode == 6 else (0, 0, 1, 1)
            require(tuple(int(n > 0) for n in counts) == want, (case, name, counts))
            report["faults"][name] = counts
        reports.append(report)
    print(json.dumps(reports, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
