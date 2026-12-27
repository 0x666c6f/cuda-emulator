# SPDX-License-Identifier: Apache-2.0
"""K03 then K02, with the addend added by either: python3 -IB check.py SPARKPLUG_ROOT"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import sqrt
from operator import mul
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1]
K02, K03, K03_SHARED, BATCH = "kernels/k02_resid_norm.cu", "kernels/k03_linear.cu", "kernels/k03_linear.cuh", "kernels/k03_batch.cu"
PINS = {
    "include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    "kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    K02: "d1ec73548e3ec4398e1190cf312e393958219665ba56fbc37bd331b7ab392fbf",
    BATCH: "2f9f5f246f4ab7199482deaafdde73b78de466f807af6cd4b61f7ededa10ebf1",
    K03: "7e4b3d789f3a46974a450074d8395391819084ea055fbc9a60ef8f87f5bc5fe6",
    K03_SHARED: "b3883b421774d56895ffa6b07f4bae4e98afae70841450fc930a4cc00bf009ef",
    "kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    "shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
}
FLAGS = ["g++", "-std=c++17", "-O1", "-Wno-attributes", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off",
         "-DSPK_L2HINT_K03=0", "-DSPARKPLUG_EMU_INT_AS_FLOAT", *(f"-I{EMU / x}" for x in ("adapters/sparkplug", "emu", "emu/include"))]
UNITS = {"api": "emu/api.cpp", "core": "emu/cuda_emu.cpp", "runtime": "adapters/sparkplug/runtime.cpp"}
NAMES = ("weight", "x", "add", "y", "streams", "weight_a", "weight_b", "out_a", "out_b")
N, K, GROUPS, THREADS = 3072, 480, 15, 768  # K02 has 768 threads a row, each with columns 2t, 2t + 1, 2t + 1536 and 2t + 1537
WRITE_GAIN, RETAIN, READ_A, READ_B, EPS = (0.7, 0.2, 0.05), (0.95, 0.8, 1.0), (0.5, 0.3, 0.2), (0.1, 0.2, 0.7), 1e-6  # of tests/linear.rs
# rows: K03's launch (file, grid, threads, shared memory), all of k_linear_decode: a K that is no multiple of 512 is not for the integer kernels
LAUNCH = {1: [3, 48, 1, 1, 512, 12704], 3: [3, 48, 1, 1, 512, 14624]}
CALLS = [(rows, late) for rows in LAUNCH for late in (0, 1)]
RUNS = [("ascending", 1, 0xEE), ("descending", 2, 0x11), ("seeded:17", 3, 0xEE), ("ascending", 4, 0x11), ("descending", 5, 0xEE), ("seeded:17", 6, 0x11)]
EPILOGUE, LATE, ALL = {(1, 0), (3, 0)}, {(1, 1), (3, 1)}, set(CALLS)
#        fault: (file, old text, new text, the calls (rows, late) that must differ from the oracle)
FAULTS = {
    "K02 rounds K03's sum before it adds": (K02, "v[2 * n] = x.x;\n          v[2 * n + 1] = x.y;",
                                            "v[2 * n] = bf16_to_f32(f32_to_bf16(x.x));\n          v[2 * n + 1] = bf16_to_f32(f32_to_bf16(x.y));", LATE),
    "K02 adds the neighbour's addend": (K02, "bf16_half(uw[n], 0)), __fadd_rn", "bf16_half(uw[n], 1)), __fadd_rn", LATE),
    "K02 reads K03's f32 rows as close as BF16 ones": (K02, "(const float2*)plain_in + (uint64_t)r * hw", "(const float2*)plain_in + (uint64_t)r * (hw / 2u)", {(3, 1)}),
    "K02 forgets SUM": (K02, "SPK_RN_READ_B | SPK_RN_SUM)", "SPK_RN_READ_B)", LATE),
    "K03 rounds its sum before it adds": (K03_SHARED, "__fadd_rn(v, bf16_to_f32(p.add[at]))", "__fadd_rn(round_bf16(v), bf16_to_f32(p.add[at]))", EPILOGUE),
    "K03 adds the first row's addend to all": (K03_SHARED, "p.add[at]", "p.add[n]", {(3, 0)}),
    "K03 rounds what it stores as f32": (K03_SHARED, "((float*)p.y)[at] = v;", "((float*)p.y)[at] = round_bf16(v);", LATE),
    "K02 writes the second stream with the first retain": (K02, "p.retain[1]", "p.retain[0]", ALL),
}


# --- the oracle: one value after the other, no threads, no kernel code --------------------------------------------------------
def f32(x):
    """A binary64 rounded to binary32. Right after one operation on binary32 values: 53 bits are enough for + * / and sqrt."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16(x):
    """The bits of a finite binary32 rounded to BF16."""
    high, low = divmod(struct.unpack("<I", struct.pack("<f", x))[0], 65536)
    return high + (low > 32768 or (low == 32768 and high % 2))


def value(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def folded(sums):
    """Neighbours at distance 16, 8, 4, 2, 1 added: how K02 adds 32 lanes, and then up to 32 warps."""
    while len(sums) > 1:
        half = len(sums) // 2
        sums = [f32(a + b) for a, b in zip(sums, sums[half:])]
    return sums[0]


def norm(row, weight):
    """K02's published order: a thread's four squares, the lanes of a warp, the warps."""
    square, threads = [f32(v * v) for v in row], []
    for t in range(THREADS):
        total = 0.0
        for column in (2 * t, 2 * t + 1, 2 * t + 2 * THREADS, 2 * t + 2 * THREADS + 1):
            total = f32(total + square[column])
        threads.append(total)
    warps = [folded(threads[w:w + 32]) for w in range(0, THREADS, 32)]
    total = folded(warps + [0.0] * (32 - len(warps)))
    scale = f32(1 / f32(sqrt(f32(f32(total / N) + f32(EPS)))))
    return [bf16(f32(f32(v * scale) * w)) for v, w in zip(row, weight)]


def answer(rows, data):
    """K03's sums, then the BF16 bits of what K03 writes with its epilogue, and of streams, out_a and out_b."""
    y, after = [], {"y": [], "streams": [], "out_a": [], "out_b": []}
    for r in range(rows):
        x = [data["x"][r][32 * g:32 * g + 32] for g in range(GROUPS)]
        totals = list(map(sum, x))
        for codes, scales, zeros in zip(data["codes"], data["scales"], data["zeros"]):
            y.append(sum(s * (sum(map(mul, c, v)) - z * t) for c, s, z, v, t in zip(codes, scales, zeros, x, totals)) / 32768)
    weights = [list(map(value, data[w])) for w in ("weight_a", "weight_b")]
    for r in range(rows):
        after["y"] += [bf16(f32(v + value(a))) for v, a in zip(y[r * N:(r + 1) * N], data["add"][r * N:])]
        update, streams = list(map(value, after["y"][r * N:])), []
        for s in range(3):
            old = data["streams"][(3 * r + s) * N:][:N]
            bits = [bf16(f32(f32(value(o) * f32(RETAIN[s])) + f32(f32(WRITE_GAIN[s]) * u))) for o, u in zip(old, update)]
            after["streams"] += bits
            streams.append(list(map(value, bits)))
        for name, gains, weight in (("out_a", READ_A, weights[0]), ("out_b", READ_B, weights[1])):
            g = list(map(f32, gains))
            after[name] += norm([f32(f32(f32(g[0] * a) + f32(g[1] * b)) + f32(g[2] * c)) for a, b, c in zip(*streams)], weight)
    return y, after


# --- synthetic calls ----------------------------------------------------------------------------------------------------------
def inputs(rows):
    """K03's sums are exact in any order: scales are 1 to 15 units of 2^-15, and the absolute values of a row's terms add up to
    less than 2^24 units."""
    rng = random.Random(rows)
    noise = lambda n, low, high: [bf16(f32(rng.uniform(low, high))) for _ in range(n)]
    assert 2 * 32 * 15 * 63 * GROUPS * 15 < 2 ** 24
    return {"codes": [[rng.choices(range(16), k=32) for _ in range(GROUPS)] for _ in range(N)],
            "scales": [rng.choices(range(1, 16), k=GROUPS) for _ in range(N)], "zeros": [rng.choices(range(16), k=GROUPS) for _ in range(N)],
            "x": [rng.choices(range(-63, 64), k=K) for _ in range(rows)], "add": noise(rows * N, -2, 2), "streams": noise(rows * 3 * N, -2, 2),
            "weight_a": noise(N, 0.8, 1.2), "weight_b": noise(N, 0.8, 1.2)}


def tiles(data):
    """The stored INT4 matrix: 16 rows a tile, codes in the order of the tensor core's operands, then scales, then zero points."""
    stride = -(-GROUPS * 296 // 128) * 128
    out = bytearray(N // 16 * stride)
    for i in range(N):
        tile, r = i // 16 * stride, i % 16
        for g in range(GROUPS):
            for c, code in enumerate(data["codes"][i][g]):
                lane, element = r % 8 * 4 + c % 8 // 2, c % 2 + 2 * (r // 8) + 4 * (c // 8 % 2)
                out[tile + 4 * ((2 * g + c // 16) * 32 + lane) + element // 2] |= code << 4 * (element % 2)
            struct.pack_into("<H", out, tile + GROUPS * 256 + 32 * g + 2 * r, bf16(data["scales"][i][g] / 32768))
            out[tile + GROUPS * 288 + 8 * g + r // 2] |= data["zeros"][i][g] << 4 * (r % 2)
    return bytes(out), stride


def image(cells, fill):
    """The buffers in one memory, 256 bytes of `fill` around each; a number is a buffer of so many bytes, not written yet."""
    memory, at = bytearray([fill]) * 256, []
    for name in NAMES:
        at.append(len(memory))
        memory += bytes([fill]) * cells[name] if isinstance(cells[name], int) else cells[name]
        memory += bytes([fill]) * (256 + -len(memory) % 128)
    return bytes(memory), at


def call(at, memory, stride, weight_bytes, rows, late):
    return struct.pack("<9q2Q13f5I", *at, stride, weight_bytes, *WRITE_GAIN, *RETAIN, *READ_A, *READ_B, EPS, N, K, rows, late, len(memory)) + memory


def prepare():
    """For each fill and call: what is sent, the memory predicted after it, and where streams, out_a and out_b are in it."""
    prepared, frozen = {0xEE: {}, 0x11: {}}, sha256()
    half = lambda cells: struct.pack(f"<{len(cells)}H", *cells)
    for rows in LAUNCH:
        data = inputs(rows)
        y, after = answer(rows, data)
        weight, stride = tiles(data)
        size = 2 * rows * N
        cells = {"weight": weight, "x": half([bf16(v) for row in data["x"] for v in row]), "y": 2 * size, "out_a": size, "out_b": size,
                 **{name: half(data[name]) for name in ("add", "streams", "weight_a", "weight_b")}}
        written = {**cells, **{name: half(after[name]) for name in ("streams", "out_a", "out_b")}}
        for fill in prepared:
            memory, at = image(cells, fill)
            for late in (0, 1):
                stored = struct.pack(f"<{len(y)}f", *y) if late else half(after["y"]) + bytes([fill]) * size  # K03 fills half of y
                want = image({**written, "y": stored}, fill)[0]
                ends = [slice(at[i], at[i] + len(written[NAMES[i]])) for i in (4, 7, 8)]
                prepared[fill][rows, late] = call(at, memory, stride, len(weight), rows, late), want, ends
                frozen.update(prepared[fill][rows, late][0] + want)
    print("ok oracle written before any build, SHA-256 of calls and answers", frozen.hexdigest())
    return prepared


# --- runs ---------------------------------------------------------------------------------------------------------------------
HEAD = struct.Struct("<i31IQ256s")


def launch(program, seed, order, calls):
    done = subprocess.run([program, str(seed)], input=b"".join(calls), capture_output=True, env=dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER=order), timeout=120)
    if done.returncode or done.stderr:
        raise RuntimeError(f"{program.name}: exit {done.returncode} {done.stderr[:200]!r}")
    results, at = [], 0
    for sent in calls:
        size = len(sent) - 160
        status, *seen, trace, message = HEAD.unpack_from(done.stdout, at)
        results.append((status, seen, trace, message.rstrip(b"\0").decode(), done.stdout[at + HEAD.size:at + HEAD.size + size]))
        at += HEAD.size + size
    if at != len(done.stdout):
        raise RuntimeError(f"{program.name}: {len(done.stdout)} bytes instead of {at}")
    return results


def compare(program, prepared, run):
    """The calls whose memory is not the predicted one, the rows for which the two orders store different bits, and what was seen."""
    order, seed, fill = run
    results = dict(zip(CALLS, launch(program, seed, order, [prepared[fill][c][0] for c in CALLS])))
    for (rows, late), (status, seen, _, message, _) in results.items():
        if status or message or seen[:13] != [2, *LAUNCH[rows], 2, rows, 1, 1, THREADS, 0]:
            raise RuntimeError(f"{program.name}, {rows} rows, late {late}: status {status} {message!r}, launches {seen[:13]}")
    ends = {c: [results[c][4][part] for part in prepared[fill][c][2]] for c in CALLS}
    return ({c for c in CALLS if results[c][4] != prepared[fill][c][1]}, {rows for rows in LAUNCH if ends[rows, 0] != ends[rows, 1]},
            [(seen[15:23], seen[23:23 + rows]) for (rows, _), (_, seen, *_) in results.items()], [r[2] for r in results.values()])


def refuse(program, prepared):
    """K02 reads f32 by pairs, so the late order needs y at 8 bytes. K03 refuses it before anything is launched."""
    sent = prepared[0xEE][3, 1][0]
    at = struct.unpack_from("<9q", sent)
    moved = struct.pack("<9q", *(a + 4 * (name == "y") for name, a in zip(NAMES, at))) + sent[72:]
    status, seen, _, message, memory = launch(program, 1, "ascending", [moved])[0]
    if (status, seen[0], message, memory) != (4, 0, "K03: a tile must be 8-byte aligned, every other buffer to a pair of its elements", sent[160:]):
        sys.exit(f"y 4 bytes off: not refused as expected: status {status} {message!r}, {seen[0]} launches")
    bad = subprocess.run([program, "1"], input=sent, capture_output=True, timeout=60, env=dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER="sideways"))
    if bad.returncode != -6 or bad.stdout or b"invalid block order" not in bad.stderr:
        sys.exit(f"an unknown block order was not refused: {bad.returncode} {bad.stderr!r}")
    print("ok f32 rows 4 bytes off are refused before a launch, no byte written; an unknown block order stops the launch")


# --- main ---------------------------------------------------------------------------------------------------------------------
def stage(root, folder):
    """Private copies of the pinned files. Nothing is compiled unless all of them have their digest."""
    for name, digest in PINS.items():
        path = root / "crates/sparkplug-cuda" / name
        data = path.read_bytes() if path.is_file() else b""
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"{name} is not the pinned one")
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)


def refuse_source(folder):
    """A checkout with one more byte in one file must not get past stage()."""
    for changed in PINS:
        root = folder / "changed" / Path(changed).name
        for name in PINS:
            path = root / "crates/sparkplug-cuda" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((folder / "cuda" / name).read_bytes() + (b" " if name == changed else b""))
        try:
            stage(root, folder / "unused")
        except ValueError as e:
            if str(e) == f"{changed} is not the pinned one":
                continue
        sys.exit(f"{changed}: a changed source was not refused")
    print(f"ok {len(PINS)} pinned files, and each refused with one more byte")


def main(root):
    with tempfile.TemporaryDirectory(prefix="k02-") as directory:
        folder = Path(directory)
        try:
            stage(root, folder / "cuda")
        except ValueError as e:
            sys.exit(f"INVALID_CASE: {e}")
        refuse_source(folder)
        prepared = prepare()

        def compiled(cuda, output, *arguments):
            subprocess.run([*FLAGS, *(f"-I{cuda / x}" for x in ("kernels", "shim", "include")), *map(str, arguments), "-o", str(output)], check=True, timeout=300)
            return output

        def kernel(cuda, source):
            number = {K02: 2, K03: 3, BATCH: 4}[source]
            return compiled(cuda, cuda / f"{number}.o", "-c", f"-DFILE_NUMBER={number}", f'-DSOURCE="{cuda / source}"',
                            *(["-DPROBE_MAIN"] if source == K03 else []), HERE / "probe.cpp")

        def faulty(number, file, old, new):
            """The one object that an edit changes, from a copy of the files with the edit."""
            cuda = folder / f"fault{number}"
            stage(root, cuda)
            text = (cuda / file).read_text()
            if text.count(old) != 1:
                raise RuntimeError(f"{old!r} is in {file} {text.count(old)} times")
            (cuda / file).write_text(text.replace(old, new))
            return kernel(cuda, K02 if file == K02 else K03)

        with ThreadPoolExecutor(4) as pool:
            cuda = folder / "cuda"
            built = {source: pool.submit(kernel, cuda, source) for source in (K03, K02, BATCH)}
            edited = [pool.submit(faulty, i, *fault[:3]) for i, fault in enumerate(FAULTS.values())]
            units = list(pool.map(lambda u: compiled(cuda, folder / f"{u[0]}.o", "-c", EMU / u[1]), UNITS.items()))
            built = {source: job.result() for source, job in built.items()}
            program = compiled(cuda, folder / "probe", *built.values(), *units)
            faults = [compiled(cuda, folder / f"probe{i}", *{**built, K02 if fault[0] == K02 else K03: job.result()}.values(), *units)
                      for i, (fault, job) in enumerate(zip(FAULTS.values(), edited))]

            refuse(program, prepared)
            wrong, parted, orders, traces = zip(*pool.map(lambda run: compare(program, prepared, run), RUNS))
            if any(wrong) or any(parted):
                sys.exit(f"MISMATCH: {wrong}, the two orders differ for rows {parted}")
            for i, (rows, late) in enumerate(CALLS):
                last = LAUNCH[rows][1]
                up, down, mixed = (orders[j][i] for j in range(3))
                if up != (list(range(8)), list(range(rows))) or down != (list(range(last))[:-9:-1], list(range(rows))[::-1]) or mixed[0] in (up[0], down[0]):
                    sys.exit(f"{rows} rows: the block orders did not take effect: {up} {down} {mixed}")
                if len({t[i] for t in traces}) != len(RUNS):
                    sys.exit(f"{rows} rows: the runs did not enter the threads differently")
                print(f"ok rows {rows}, {'K02 adds' if late else 'K03 adds'}: {len(RUNS)} runs, every byte of memory; first seeded blocks {mixed[0]}, K02 {mixed[1]}")
            print("ok streams, out_a and out_b have the same bits in both orders, in each run")

            jobs = [[pool.submit(compare, p, prepared, run) for run in RUNS[:3]] for p in faults]
            for (what, (*_, expected)), found in zip(FAULTS.items(), jobs):
                apart = {rows for rows in LAUNCH if ((rows, 0) in expected) != ((rows, 1) in expected)}
                for wrong, parted, *_ in (job.result() for job in found):
                    if (wrong, parted) != (expected, apart):
                        sys.exit(f"fault '{what}': expected {sorted(expected)}, got {sorted(wrong)}; orders apart for rows {parted}, expected {apart}")
                print(f"ok fault found in {len(expected)} of {len(CALLS)} calls, as predicted, in each run; the two orders part for {len(apart)} of {len(LAUNCH)} row counts: {what}")
    print("K02 after K03: synthetic CPU cases only. No device parity and no production coverage.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
