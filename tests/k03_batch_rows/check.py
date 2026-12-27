# SPDX-License-Identifier: Apache-2.0
"""K03's FP16 batch kernels on synthetic matrices: python3 -IB check.py SPARKPLUG_ROOT"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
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
KERNEL, LAUNCHER = "kernels/k03_batch.cu", "kernels/k03_linear.cu"
PINS = {
    "include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    "kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    KERNEL: "2f9f5f246f4ab7199482deaafdde73b78de466f807af6cd4b61f7ededa10ebf1",
    LAUNCHER: "7e4b3d789f3a46974a450074d8395391819084ea055fbc9a60ef8f87f5bc5fe6",
    "kernels/k03_linear.cuh": "b3883b421774d56895ffa6b07f4bae4e98afae70841450fc930a4cc00bf009ef",
    "kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    "shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
}
FLAGS = ["g++", "-std=c++17", "-O1", "-Wno-attributes", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off",
         # plain weight loads, and the adapter's __int_as_float for the integer kernels, which are compiled but not launched
         "-DSPK_L2HINT_K03=0", "-DSPARKPLUG_EMU_INT_AS_FLOAT", *(f"-I{EMU / x}" for x in ("adapters/sparkplug", "emu", "emu/include"))]
UNITS = {"api": "emu/api.cpp", "core": "emu/cuda_emu.cpp", "runtime": "adapters/sparkplug/runtime.cpp"}
INT4, MXFP8 = 16, 17
NONE, ADD, WHT, F32, HALF = 0, 2, 3, 4, 5
MASK = 0x9E3779B97F4A7C15
NAMES = ("weight", "x", "y", "add", "sums 0", "sums 1")
SIDE, FIRST = dict(lane=1, forked=1, room=1), dict(room=1, room_after=2)
# name: (format, N, K, rows, epilogue, column ranges asked for, column ranges, state of the runtime,
#        launch of the batch kernel: (its rows / 8, grid x, grid y, threads a block, bytes of shared memory))
CASES = {
    "MXFP8 5 rows of 8192": (MXFP8, 32, 8192, 5, F32, 0, 8, {}, (1, 2, 2, 128, 66560)),
    "MXFP8 17 rows": (MXFP8, 64, 736, 17, ADD, 0, 8, {}, (3, 4, 1, 256, 37888)),
    "MXFP8 32 rows in two windows": (MXFP8, 64, 3072, 32, WHT, 2, 2, {}, (4, 4, 2, 32, 50176)),
    "MXFP8 73 tiles": (MXFP8, 1168, 256, 10, NONE, 0, 8, {}, (2, 37, 1, 512, 9216)),
    "MXFP8 73 tiles in two rounds": (MXFP8, 1168, 256, 10, NONE, 0, 8, FIRST, (2, 19, 1, 512, 9216)),
    "INT4 5 rows of 8224": (INT4, 16, 8224, 5, F32, 0, 8, {}, (1, 1, 2, 128, 72832)),
    "INT4 10 rows rotated": (INT4, 128, 512, 10, WHT, 0, 8, {}, (2, 8, 1, 256, 18432)),
    "INT4 24 rows on the side lane": (INT4, 64, 736, 24, F32, 0, 8, SIDE, (3, 4, 1, 256, 40192)),
    "INT4 25 rows": (INT4, 16, 288, 25, HALF, 0, 8, {}, (4, 1, 1, 256, 35840)),
}
RUNS = [("ascending", 1, 0xEE), ("descending", 2, 0x11), ("seeded:17", 3, 0xEE), ("ascending", 4, 0x11), ("descending", 5, 0xEE), ("seeded:17", 6, 0x11)]
ALL = set(CASES)
cases = lambda test: {name for name, case in CASES.items() if test(*case)}
WIDE = cases(lambda f, n, k, rows, *_: rows > 8)
INTEGER = cases(lambda f, *_: f == INT4)
ORDER = "ranges added from the last"  # its cases come from the oracle: those with another answer in that order
#        fault: (old text, new text, the cases that must differ)
FAULTS = {
    ORDER: ("if (k < KS) v += q[k];", "if (k < KS) v += q[KS - 1u - k];", None),
    "ranges one row too close": ("src[(uint64_t)k * R * p.n]", "src[(uint64_t)k * (R - 1u) * p.n]", ALL),
    "every range as wide as the shortest": ("g1 = (kr + 1u) * G / KS;", "g1 = g0 + G / KS;", cases(lambda f, n, k, r, e, h, ks, *_: k // 32 % ks)),
    "always the first lane's sums": ("linear_parts[rt->lane ? 1 : 0]", "linear_parts[0]", cases(lambda *c: c[7].get("lane"))),
    "one row past an odd number": ("if (m + 1u < R) {\n          o[p.n] =", "if (m < R) {\n          o[p.n] =", cases(lambda f, n, k, rows, *_: rows % 2)),
    "two rows of a pair the same": ("o[p.n] = tot[b][1];", "o[p.n] = tot[b][0];", ALL),
    "rows 0 to 7 for all": ("* (uint32_t)NB + (uint32_t)b) * 32u + lane", "* (uint32_t)NB) * 32u + lane", WIDE),
    "sums of rows 0 to 7 for all": ("s0 = sx[gi * (uint32_t)NB * 8u + (uint32_t)b * 8u", "s0 = sx[gi * (uint32_t)NB * 8u", WIDE & INTEGER),
    "a zero point of the wrong half": ("fmaf(-gs.z_hi, s1,", "fmaf(-gs.z_lo, s1,", INTEGER),
    "only the first window staged": ("(r == 0u || nw > 1u) {\n        if (r + w > 0u)", "(w == 0u) {\n        if (r + w > 0u)", {"MXFP8 32 rows in two windows"}),
    "a round goes on at the next tiles": ("tile += per_round;\n  }\n}\n\n/* ---- the sum over", "tile += bp.tb;\n  }\n}\n\n/* ---- the sum over", {"MXFP8 73 tiles in two rounds"}),
    # Not found where 256 threads write 256 INT4 sums: each warp then reads the 32 it wrote, and its first mma is a wait for them.
    "no barrier after the staging": ("        __syncthreads();\n      }\n      if (!live) continue;\n      const uint32_t ga", "      }\n      if (!live) continue;\n      const uint32_t ga",
                                   ALL - {"INT4 10 rows rotated"}),
    "no barrier before the rotation": ("if (!rotate) return;\n  __syncthreads();", "if (!rotate) return;", cases(lambda f, n, k, r, epilogue, *_: epilogue == WHT)),
}


# --- the oracle: one value after the other, no threads, no kernel code --------------------------------------------------------
def f32(x):
    """A binary64 rounded to binary32. Every x below is exact, so this is the only rounding."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16(x):
    """The bits of a finite binary32 rounded to BF16."""
    high, low = divmod(struct.unpack("<I", struct.pack("<f", x))[0], 65536)
    return high + (low > 32768 or (low == 32768 and high % 2))


def value(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def answer(name, data, backwards=False):
    """The sums of every column range [range][row][n], and y as its bytes, by the published order of a row's sums: 32 columns
    at a time and rounded after each, over one range of the columns; then range after range."""
    _, n, k, rows, epilogue, _, ranges, *_ = CASES[name]
    codes, scales, zeros, x = data["codes"], data["scales"], data["zeros"], data["x"]
    groups, sums, y = k // 32, [0.0] * (ranges * rows * n), []
    for r in range(rows):
        columns = [x[r][32 * g:32 * g + 32] for g in range(groups)]
        totals = list(map(sum, columns))
        row = []
        for i in range(n):
            products = [sum(map(mul, codes[i][g], columns[g])) - zeros[i][g] * totals[g] for g in range(groups)]
            if max(map(abs, products)) > 2 ** 24:
                sys.exit("INVALID_CASE: a sum of 32 products is not exact in binary32")
            for part in range(ranges):
                total = 0.0
                for g in range(part * groups // ranges, (part + 1) * groups // ranges):
                    total = f32(total + scales[i][g] * products[g] * data["unit"])
                sums[(part * rows + r) * n + i] = total
            total = 0.0
            for part in range(ranges)[::-1 if backwards else 1]:
                total = f32(total + sums[(part * rows + r) * n + i])
            row.append(total)
        if epilogue == ADD:
            row = [f32(v + value(a)) for v, a in zip(row, data["add"][r * n:])]
        if epilogue == WHT:
            row = [rotated(row[i:i + 64], j) for i in range(0, n, 64) for j in range(64)]
        y.append(struct.pack(f"<{n}f", *row) if epilogue == F32 else struct.pack(f"<{n}e", *row) if epilogue in (WHT, HALF) else struct.pack(f"<{n}H", *map(bf16, row)))
    return sums, y


def rotated(v, j):
    total = 0.0
    for i, a in enumerate(v):
        total = f32(total - a if (MASK >> i & 1) ^ bin(i & j).count("1") % 2 else total + a)
    return total / 8


# --- synthetic calls ----------------------------------------------------------------------------------------------------------
def inputs(name):
    fmt, n, k, rows, epilogue, *_ = CASES[name]
    rng, groups = random.Random(name.split(" in two rounds")[0]), k // 32  # the same matrix in one round and in two
    data = {"x": [rng.choices(range(-3, 4), k=k) for _ in range(rows)], "add": [bf16(rng.randint(-999, 999) / 8) for _ in range(rows * n)]}
    if fmt == INT4:
        data["raw"] = [[rng.choices(range(16), k=32) for _ in range(groups)] for _ in range(n)]
        data["codes"], data["unit"] = data["raw"], 1.0
        data["scales"] = [[(1 + rng.randrange(128) / 128) * 2.0 ** rng.randint(-12, 0) for _ in range(groups)] for _ in range(n)]
        data["zeros"] = [rng.choices(range(16), k=groups) for _ in range(n)]
    else:
        # E4M3 up to 120, in units of 2^-9; larger codes would need more than 24 bits for 32 products
        number = lambda c: (-1) ** (c >> 7) * (c & 7 if c >> 3 & 15 == 0 else (8 + (c & 7)) << ((c >> 3 & 15) - 1))
        table = {c: number(c) for c in range(256) if c >> 3 & 15 < 14}
        data["raw"] = [[rng.choices(list(table), k=32) for _ in range(groups)] for _ in range(n)]
        data["codes"], data["unit"] = [[[table[c] for c in g] for g in row] for row in data["raw"]], 2.0 ** -9
        data["scales"] = [[2.0 ** rng.randint(-12, 0) for _ in range(groups)] for _ in range(n)]
        data["zeros"] = [[0] * groups] * n
    return data


def tiles(fmt, data, n, groups):
    """The stored matrix: 16 rows a tile, codes in the order of the tensor core's operands, then scales, then zero points."""
    group = 256 if fmt == INT4 else 512
    stride = -(-groups * (296 if fmt == INT4 else 528) // 128) * 128
    out = bytearray(b"\x77" * (n // 16 * stride))
    for i in range(n):
        tile, r = i // 16 * stride, i % 16
        for g in range(groups):
            scale, zero = data["scales"][i][g], data["zeros"][i][g]
            for c, code in enumerate(data["raw"][i][g]):
                lane, element = r % 8 * 4 + c % 8 // 2, c % 2 + 2 * (r // 8) + 4 * (c // 8 % 2)
                word = (2 * g + c // 16) * 32 + lane
                if fmt == MXFP8:
                    out[tile + 8 * word + element] = code
                else:
                    at, high = tile + 4 * word + element // 2, element % 2
                    out[at] = out[at] & (15 if high else 240) | code << 4 * high
            if fmt == MXFP8:
                out[tile + groups * group + 16 * g + r] = bf16(scale) >> 7
            else:
                struct.pack_into("<H", out, tile + groups * group + 32 * g + 2 * r, bf16(scale))
                at = tile + groups * 288 + 8 * g + r // 2
                out[at] = out[at] & (15 if r % 2 else 240) | zero << 4 * (r % 2)
    return bytes(out), stride


def image(cells, fill, guard):
    """The buffers in one memory, `guard` bytes of `fill` around each; a number is a buffer of so many bytes, not written yet."""
    memory, at = bytearray([fill]) * guard, dict.fromkeys(NAMES, -1)
    for name, content in cells.items():
        at[name] = len(memory)
        memory += bytes([fill]) * content if isinstance(content, int) else content
        memory += bytes([fill]) * (guard + -len(memory) % 128)
    return bytes(memory), at


def call(at, memory, fmt, n, k, rows, epilogue, ksplit, stride, bytes_, lane=0, forked=0, room=0, room_after=0):
    return struct.pack("<6q3Q10I", *(at[x] for x in NAMES), stride, MASK, bytes_, fmt, n, k, rows, epilogue, ksplit, lane, forked, room, len(memory)) + memory


HEAD = struct.Struct("<ii24IQ256s")


def launch(program, seed, order, calls):
    done = subprocess.run([program, str(seed)], input=b"".join(calls), capture_output=True, env=dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER=order), timeout=120)
    if done.returncode or done.stderr:
        raise RuntimeError(f"{program.name}: exit {done.returncode} {done.stderr[:200]!r}")
    results, at = [], 0
    for sent in calls:
        size = len(sent) - 112
        status, room, *seen, trace, message = HEAD.unpack_from(done.stdout, at)
        results.append((status, room, seen, trace, message.rstrip(b"\0").decode(), done.stdout[at + HEAD.size:at + HEAD.size + size]))
        at += HEAD.size + size
    if at != len(done.stdout):
        raise RuntimeError(f"{program.name}: {len(done.stdout)} bytes instead of {at}")
    return results


def expected_launches(name):
    fmt, n, *_, state, (batch, x, y, threads, shared) = CASES[name]
    return [2, 100 + 10 * (fmt == MXFP8) + batch, 0, x, y, 1, threads, shared, 200, state.get("forked", 0), -(-n // 64), 1, 1, 512, 0]


def compare(program, prepared, run, fault=False):
    """The cases whose memory is not the predicted one, the block orders seen and the traces. Status and launches must be right, but for a fault."""
    order, seed, fill = run
    results, wrong = launch(program, seed, order, [prepared[fill][n][0] for n in CASES]), set()
    for (name, case), (status, room, seen, _, message, memory) in zip(CASES.items(), results):
        if not fault and (status or message or room != case[7].get("room_after", case[7].get("room", 0)) or seen[:15] != expected_launches(name)):
            raise RuntimeError(f"{program.name}, {name}: status {status} {message!r}, room {room}, launches {seen}")
        if memory != prepared[fill][name][1]:
            wrong.add(name)
    return wrong, [r[2][16:16 + r[2][15]] for r in results], [r[3] for r in results]


# --- calls that must not launch -----------------------------------------------------------------------------------------------
def refuse(program):
    memory, listed = b"\x5a" * 65536, []
    aligned = "K03: a tile must be 8-byte aligned, every other buffer to a pair of its elements"
    for fmt, label, group in ((INT4, "INT4G32_T16", 296), (MXFP8, "MXFP8_T16", 528)):
        def add(what, message, n=64, k=288, rows=9, epilogue=NONE, stride=9 * group + 120, **moved):
            at = {**dict.fromkeys(NAMES, 256), **moved}
            listed.append((f"{label}, {what}", message, call(at, memory, fmt, n, k, rows, epilogue, 0, stride, 4096)))
        for name in ("weight", "x", "y"):
            add(f"no {name}", "K03: null weight, input or output", **{name: -1})
        for shape in (dict(n=0), dict(k=0), dict(rows=0)):
            add(f"empty {shape}", "K03: empty shape", **shape)
        add("epilogue 6", "K03: unknown epilogue 6", epilogue=6)
        add("no addend", "K03: ADD_BF16 without an addend", epilogue=ADD, add=-1)
        add("80 rotated", "K03: the WHT64 epilogue needs N multiple of 64", n=80, epilogue=WHT)
        for n, k in ((72, 288), (64, 272)):
            add(f"{n} x {k}", f"K03: malformed {label} [{n}, {k}]", n=n, k=k)
        add("a stride below a tile", f"K03: malformed {label} [64, 288]", stride=9 * group - 8)
        add("a stride 2 bytes off", aligned, stride=9 * group + 2)
        for name, shift, epilogue in (("weight", 4, NONE), ("x", 2, NONE), ("y", 2, NONE), ("y", 4, F32), ("add", 2, ADD)):
            add(f"{name} {shift} bytes off", aligned, epilogue=epilogue, **{name: 256 + shift})
    for (what, message, _), got in zip(listed, launch(program, 1, "ascending", [sent for *_, sent in listed])):
        if (got[0], got[2][0], got[4], got[5]) != (4, 0, message, memory):
            sys.exit(f"{what}: not refused as expected: status {got[0]} {got[4]!r}, {got[2][0]} launches")
    print(f"ok {len(listed)} calls refused before a launch, with the published status and message and no byte written")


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


def prepare():
    """For each fill and case: the call, the memory predicted after it, and the same for every row alone. Also the cases whose
    y has another value when the ranges are added from the last."""
    prepared, alone, frozen, sensitive = {0xEE: {}, 0x11: {}}, [], sha256(), set()
    for name, (fmt, n, k, rows, epilogue, ksplit, ranges, state, _) in CASES.items():
        data = inputs(name)
        weight, stride = tiles(fmt, data, n, k // 32)
        sums, y = answer(name, data)
        if answer(name, data, backwards=True)[1] != y:
            sensitive.add(name)
        size, lane = 4 * len(sums), state.get("lane", 0)
        cells = {"weight": weight, "x": struct.pack(f"<{rows * k}H", *(bf16(float(v)) for row in data["x"] for v in row)),
                 "y": rows * len(y[0]), "sums 0": size, "sums 1": size}
        if epilogue == ADD:
            cells["add"] = struct.pack(f"<{rows * n}H", *data["add"])
        after = {**cells, "y": b"".join(y), f"sums {lane}": struct.pack(f"<{len(sums)}f", *sums)}
        shape = fmt, n, k
        for fill in prepared:
            memory, at = image(cells, fill, max(256, 4 * n))  # room for one row more
            prepared[fill][name] = call(at, memory, *shape, rows, epilogue, ksplit, stride, len(weight), **state), image(after, fill, max(256, 4 * n))[0]
            frozen.update(b"".join(prepared[fill][name]))
        for r in range(rows):
            here = {**at, "x": at["x"] + 2 * k * r, "y": at["y"] + len(y[0]) * r, "add": at["add"] + 2 * n * r if epilogue == ADD else -1}
            start = here["y"]
            want = memory[:start] + y[r] + memory[start + len(y[0]):]
            alone.append((name, call(here, memory, *shape, 1, epilogue, ksplit, stride, len(weight)), want))
            frozen.update(want)
    print("ok oracle written before any build, SHA-256 of calls and answers", frozen.hexdigest())
    return prepared, alone, sensitive


def main(root):
    with tempfile.TemporaryDirectory(prefix="k03-") as directory:
        folder = Path(directory)
        cuda = folder / "cuda"
        try:
            stage(root, cuda)
        except ValueError as e:
            sys.exit(f"INVALID_CASE: {e}")
        refuse_source(folder)
        kernel = (cuda / KERNEL).read_text()
        prepared, alone, sensitive = prepare()

        def compiled(output, *arguments):
            subprocess.run([*FLAGS, *(f"-I{cuda / x}" for x in ("kernels", "shim", "include")), *map(str, arguments), "-o", str(output)], check=True, timeout=300)

        def unit(name):
            if name in UNITS:
                compiled(folder / f"{name}.o", "-c", EMU / UNITS[name])
            else:
                compiled(folder / "launcher.o", "-c", "-DPROBE_MAIN", f'-DK03_SOURCE="{cuda / LAUNCHER}"', HERE / "probe.cpp")
            return folder / f"{name}.o"

        def build(number, edit=None):
            text = kernel
            if edit:
                if text.count(edit[0]) != 1:
                    raise RuntimeError(f"{edit[0]!r} is in the kernel {text.count(edit[0])} times")
                text = text.replace(*edit)
            source, program = cuda / f"kernels/build{number}.cu", folder / f"build{number}"
            source.write_text(text)
            compiled(folder / f"batch{number}.o", "-c", f'-DK03_SOURCE="{source}"', HERE / "probe.cpp")
            return program

        with ThreadPoolExecutor(4) as pool:
            units = pool.map(unit, (*UNITS, "launcher"))
            jobs = [pool.submit(build, i, edit) for i, edit in enumerate((None, *(f[:2] for f in FAULTS.values())))]
            objects, programs = list(units), [job.result() for job in jobs]
            for number, program in enumerate(programs):
                compiled(program, folder / f"batch{number}.o", *objects)

            refuse(programs[0])
            bad = subprocess.run([programs[0], "1"], input=prepared[0xEE]["INT4 25 rows"][0], capture_output=True, timeout=60,
                                 env=dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER="sideways"))
            if bad.returncode != -6 or bad.stdout or b"invalid block order" not in bad.stderr:
                sys.exit(f"an unknown block order was not refused: {bad.returncode} {bad.stderr!r}")
            print("ok an unknown block order stops the launch")

            wrong, orders, traces = zip(*pool.map(lambda run: compare(programs[0], prepared, run), RUNS))
            if any(wrong):
                sys.exit(f"MISMATCH: {wrong}")
            for i, (name, case) in enumerate(CASES.items()):
                blocks = case[8][1] * case[8][2]
                up, down, mixed = (orders[j][i] for j in range(3))
                if up != list(range(blocks))[:8] or down != list(range(blocks))[:-9:-1] or (blocks > 3 and mixed in (up, down)):
                    sys.exit(f"{name}: the block orders did not take effect: {up} {down} {mixed}")
                if len({t[i] for t in traces}) != len(RUNS):
                    sys.exit(f"{name}: the runs did not enter the threads differently")
                print(f"ok {name}: {len(RUNS)} runs, every byte of memory; first seeded blocks {mixed}")

            for (name, _, want), got in zip(alone, launch(programs[0], 7, "seeded:17", [sent for _, sent, _ in alone])):
                fmt, n, *_ = CASES[name]
                if got[0] or got[2][:2] != [1, 310 if fmt == MXFP8 else 300] or got[5] != want:
                    sys.exit(f"{name}: a row alone is not as predicted: status {got[0]} {got[4]!r}, launches {got[2][:8]}")
            print(f"ok {len(alone)} rows alone, by k_linear_decode: the bits they have in the batch")

            def seek(item):
                (what, (_, _, expected)), program = item
                return what, sensitive if what == ORDER else expected, [compare(program, prepared, run, fault=True)[0] for run in RUNS[:3]]

            for what, expected, wrong in pool.map(seek, zip(FAULTS.items(), programs[1:])):
                if not expected or any(w != expected for w in wrong):
                    sys.exit(f"fault '{what}': expected {sorted(expected)}, got {[sorted(w) for w in wrong]}")
                print(f"ok fault found in {len(expected)} of {len(CASES)} cases, as predicted, in each run: {what}")
    print("K03: synthetic CPU cases only. No device parity and no production coverage.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
