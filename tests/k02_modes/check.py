# SPDX-License-Identifier: Apache-2.0
"""K02's PLAIN, PAIR and single operations on synthetic rows: python3 -IB check.py SPARKPLUG_ROOT"""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from hashlib import sha256
from math import isqrt
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1]
KERNEL = "kernels/k02_resid_norm.cu"
PINS = {
    "include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    "kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    KERNEL: "d1ec73548e3ec4398e1190cf312e393958219665ba56fbc37bd331b7ab392fbf",
    "kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    "shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
}
FLAGS = ["g++", "-std=c++17", "-O1", "-Wno-attributes", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init",
         "-ffp-contract=off", *(f"-I{EMU / x}" for x in ("adapters/sparkplug", "emu", "emu/include"))]
UNITS = {"api": "emu/api.cpp", "core": "emu/cuda_emu.cpp", "runtime": "adapters/sparkplug/runtime.cpp"}
WRITE, READ_A, READ_B, PLAIN, PAIR, SUM, TAP = (1 << i for i in range(7))
NAMES = ("streams", "update", "out_a", "out_b", "plain_in", "weight_a", "weight_b")
EXACT = (1.0, 0.5, -1.0, 1.0, -1.0, 0.5, 0.5, 1.0, -0.5, 1.0, -0.5, 0.25)  # write_gain, retain, read_a, read_b
ROUNDED = (0.7, 0.2, 0.05, 0.95, 0.8, 1.1) + EXACT[6:]
EPS = 0.0625
#        name: (operations, d_model, rows, gains, threads a block, words a thread)
CASES = {
    "plain 2": (PLAIN, 2, 5, EXACT, 32, 2),
    "plain 66": (PLAIN, 66, 5, EXACT, 32, 2),
    "pair 66": (PLAIN | PAIR, 66, 5, EXACT, 32, 2),
    "read_a 66": (READ_A, 66, 5, EXACT, 32, 2),
    "plain 4096": (PLAIN, 4096, 3, EXACT, 1024, 2),
    "pair 4098": (PLAIN | PAIR, 4098, 3, EXACT, 1024, 4),
    "read_b 4098": (READ_B, 4098, 3, EXACT, 1024, 4),
    "write 4098": (WRITE, 4098, 3, ROUNDED, 1024, 4),
    "all 4098": (WRITE | SUM | READ_A | READ_B, 4098, 3, EXACT, 1024, 4),
    "plain 8192": (PLAIN, 8192, 5, EXACT, 1024, 4),
}
RUNS = [(order, seed, fill) for order, seed in (("ascending", 1), ("descending", 2), ("seeded:17", 3)) for fill in (0xEE, 0x11)]
PAIRS, WIDE = {"pair 66", "pair 4098"}, {n for n, c in CASES.items() if c[5] == 4}
NORMS = set(CASES) - {"write 4098"}
#        fault: (old text, new text, the cases that must differ)
FAULTS = {
    "PAIR rows one row apart": ("r * (pair ? 2u * hw : hw)", "r * hw", PAIRS),
    "PAIR stores both on one side": ("pair ? oa + hw : out_b", "pair ? oa : out_b", PAIRS),
    "PAIR norms one input twice": ("load_words<W>(xb, update", "load_words<W>(xb, plain_in", PAIRS),
    "second norm with the first weight": ("load_words<W>(wb, weight_b", "load_words<W>(wb, weight_a", PAIRS | {"read_b 4098", "all 4098"}),
    "wide rows with two words a thread": ("hw > 2u * threads ?", "hw > 4u * threads ?", WIDE),
    "no barrier before the block's sum": ("  __syncthreads();\n", "", NORMS & (WIDE | {"plain 4096"})),
    "half the warps in the block's sum": ("(blockDim.x >> 5)", "(blockDim.x >> 6)", NORMS),
    "no eps in the first norm": ("ta / (float)p.d + p.eps", "ta / (float)p.d", NORMS - {"read_b 4098"}),
    "one word past the row": ("if (i < hw) p[i] = v[n];", "if (i <= hw) p[i] = v[n];", set(CASES) - {"plain 4096", "plain 8192"}),
    "second stream with the first retain": ("p.retain[1]", "p.retain[0]", {"write 4098", "all 4098"}),
    "second mix with the first gains": ("resid_mix(p.read_b", "resid_mix(p.read_a", {"read_b 4098", "all 4098"}),
}
# Not a fault here: the inputs make every partial sum of squares exact, so a compiler that fuses `s += m * m` changes no bit.
FUSED = [(f"s += {m} * {m};", f"s = fmaf({m}, {m}, s);") for m in ("m[2 * n]", "m[2 * n + 1]")]


# --- the oracle: one value after the other, no threads, no kernel code --------------------------------------------------------
def f32(x):
    """A binary64 rounded to binary32. Products of two binary32 are exact before it; for sums, 53 bits make it one rounding."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def nearest(x):
    """A positive Fraction rounded to binary32, normal numbers only."""
    e = x.numerator.bit_length() - x.denominator.bit_length()
    e -= x < Fraction(2) ** e
    unit = Fraction(2) ** (e - 23)
    assert -126 <= e < 127
    return Fraction(round(x / unit)) * unit  # half to even


def root(x):
    k = 64 + x.denominator.bit_length()
    n = x * 4 ** k
    assert n.denominator == 1
    r = isqrt(n.numerator)
    return nearest(Fraction(2 * r + (r * r != n), 2 * 2 ** k))  # the last bit says "a little more"


def bf16(x):
    """The bits of a finite binary32 rounded to BF16."""
    high, low = divmod(struct.unpack("<I", struct.pack("<f", x))[0], 65536)
    return high + (low > 32768 or (low == 32768 and high % 2))


def value(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def norm(row, weight, eps):
    squares = [Fraction(x) ** 2 for x in row]
    total, unit = sum(squares), Fraction(1, max(s.denominator for s in squares))
    if total / unit > 2 ** 24:
        sys.exit("INVALID_CASE: a sum of squares is not exact in binary32")
    mean = nearest(nearest(total / len(row)) + Fraction(eps)) if total else nearest(Fraction(eps))
    scale = float(nearest(1 / root(mean)))
    return [bf16(f32(f32(x * scale) * w)) for x, w in zip(row, weight)]


def answer(ops, d, rows, gains, data):
    """What every buffer holds afterwards, as BF16 bits (plain_in of SUM: values)."""
    after = {k: list(v) for k, v in data.items()}
    gain, retain, read_a, read_b = (tuple(map(f32, gains[i:i + 3])) for i in (0, 3, 6, 9))
    weights = [list(map(value, data[w])) if w in data else None for w in ("weight_a", "weight_b")]
    for r in range(rows):
        part = lambda name, n=1, at=0: slice((n * r + at) * d, (n * r + at + 1) * d)
        if ops & PLAIN:
            n = 2 if ops & PAIR else 1
            for i, name in enumerate(("plain_in", "update")[:n]):
                after["out_a"][part(name, n, i)] = norm(list(map(value, data[name][part(name)])), weights[i], EPS)
            continue
        streams = [list(map(value, data["streams"][part("streams", 3, s)])) for s in range(3)]
        if ops & WRITE:
            update = list(map(value, data["update"][part("update")]))
            if ops & SUM:
                update = [value(bf16(f32(a + b))) for a, b in zip(data["plain_in"][part("plain_in")], update)]
            for s in range(3):
                bits = [bf16(f32(f32(x * retain[s]) + f32(gain[s] * u))) for x, u in zip(streams[s], update)]
                after["streams"][part("streams", 3, s)] = bits
                streams[s] = list(map(value, bits))
        for bit, g, w, out in ((READ_A, read_a, weights[0], "out_a"), (READ_B, read_b, weights[1], "out_b")):
            if ops & bit:
                mix = [f32(f32(f32(g[0] * a) + f32(g[1] * b)) + f32(g[2] * c)) for a, b, c in zip(*streams)]
                after[out][part(out)] = norm(mix, w, EPS)
    return after


# --- synthetic calls ----------------------------------------------------------------------------------------------------------
def inputs(name):
    ops, d, rows, gains, threads, words = CASES[name]
    rng = random.Random(name)
    first = min((d - 1) // (2 * threads) * 2 * threads, d - 1)  # the column where the last used word of a thread starts

    def noisy(n, most):
        """Rows of `d`: small integers, the same 64 times smaller (eps counts), and one lone value at three places."""
        lone = {2: d - 1, 3: first, 4: d // 2 - 1}
        return [bf16(float(rng.randint(-most, most) or 1) / (64 if r == 1 else 1)) if r not in lone else bf16(96.0 if c == lone[r] else 0.0)
                for r in range(rows) for _ in range(n) for c in range(d)]

    weight = lambda: [bf16(rng.choice((-1, 1)) * (1 + rng.randrange(128) / 128)) for _ in range(d)]
    data = {}
    if ops & PLAIN:
        data["plain_in"], data["out_a"] = noisy(1, 31), [None] * d * rows * (2 if ops & PAIR else 1)
        if ops & PAIR:
            data["update"] = noisy(1, 30)
    else:
        data["streams"] = [bf16(f32(rng.uniform(-2, 2))) for _ in range(3 * d * rows)] if gains is ROUNDED else noisy(3, 7)
        if ops & WRITE:
            data["update"] = [bf16(f32(rng.uniform(-2, 2))) for _ in range(d * rows)] if gains is ROUNDED else noisy(1, 5)
        if ops & SUM:
            data["plain_in"] = [rng.randint(-5, 5) / (64 if r == 1 else 1) for r in range(rows) for _ in range(d)]
        # READ_B alone does not write out_a, but the kernel forms its row's address there before it looks at the operations
        data.update({out: [None] * d * rows for bits, out in ((READ_A | READ_B, "out_a"), (READ_B, "out_b")) if ops & bits})
    data.update(weight_a=weight(), weight_b=weight())  # also the one that the call does not use
    return data


def image(data, fill):
    """The buffers in one memory, 256 bytes of `fill` around each; a None is not written yet. Returns (memory, offsets)."""
    memory, at = bytearray([fill]) * 256, dict.fromkeys(NAMES, -1)
    for name, cells in data.items():
        at[name] = len(memory)
        if isinstance(cells[0], float):
            memory += struct.pack(f"<{len(cells)}f", *cells)
        else:
            memory += struct.pack(f"<{len(cells)}H", *(fill * 257 if c is None else c for c in cells))
        memory += bytes([fill]) * (256 + -len(memory) % 128)
    return bytes(memory), at


def call(at, gains, ops, rows, d, memory, null_args=0):
    return struct.pack("<7q13f5I", *(at[n] for n in NAMES), *gains, EPS, ops, rows, d, null_args, len(memory)) + memory


HEAD = struct.Struct("<i18IQ256s")


def launch(program, seed, order, calls):
    env = dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER=order)
    done = subprocess.run([program, str(seed)], input=b"".join(calls), capture_output=True, env=env, timeout=60)
    if done.returncode or done.stderr:
        raise RuntimeError(f"{program.name}: exit {done.returncode} {done.stderr[:200]!r}")
    results, at = [], 0
    for sent in calls:
        size = len(sent) - 128
        status, *seen, trace, message = HEAD.unpack_from(done.stdout, at)
        results.append((status, seen, trace, message.rstrip(b"\0").decode(), done.stdout[at + HEAD.size:at + HEAD.size + size]))
        at += HEAD.size + size
    if at != len(done.stdout):
        raise RuntimeError(f"{program.name}: {len(done.stdout)} bytes instead of {at}")
    return results


def compare(program, prepared, fault=False):
    """The cases whose memory is not the predicted one, in each run, and the orders seen. Status and launch must be, but for a fault."""
    wrong, orders, traces = [], [], []
    for order, seed, fill in RUNS:
        results = launch(program, seed, order, [prepared[fill][n][0] for n in CASES])
        bad = set()
        for (name, (ops, d, rows, _, threads, words)), (status, seen, trace, message, memory) in zip(CASES.items(), results):
            if not fault and (status or message or seen[:9] != [1, rows, 1, 1, threads, 1, 1, 0, words] or seen[9] != rows or sorted(seen[10:10 + rows]) != list(range(rows))):
                raise RuntimeError(f"{program.name}, {name}: status {status} {message!r}, launch {seen}")
            if memory != prepared[fill][name][1]:
                bad.add(name)
        wrong.append(bad)
        orders.append([r[1][10:10 + c[2]] for r, c in zip(results, CASES.values())])
        traces.append([r[2] for r in results])
    return wrong, orders, traces


# --- calls that must not launch -----------------------------------------------------------------------------------------------
def refusals():
    every = dict.fromkeys(NAMES, 256)
    without = lambda *names, **other: {**every, **dict.fromkeys(names, -1), **other}
    size = lambda d: f"K02: d_model {d} is odd or above 8192, or a buffer is not 4-byte aligned"
    pair, null = "K02: PAIR needs plain_in, update, out_a and both weights", "K02: "
    both = PLAIN | PAIR
    yield "no arguments", every, PLAIN, 1, 64, 4, "K02: null arguments", 1
    for what, at, ops, rows, d, status, message in (
        ("no rows", every, PLAIN, 0, 64, 4, "K02: empty window"),
        ("no columns", every, PLAIN, 1, 0, 4, "K02: empty window"),
        ("odd width", every, PLAIN, 1, 65, 2, size(65)),
        ("too wide", every, PLAIN, 1, 8194, 2, size(8194)),
        *((f"{n} not aligned", without(**{n: 258}), PLAIN, 1, 64, 2, size(64)) for n in NAMES),
        ("PAIR alone", every, PAIR, 1, 64, 4, "K02: PAIR goes with PLAIN only"),
        ("PAIR with a read", every, both | READ_A, 1, 64, 4, "K02: PAIR goes with PLAIN only"),
        *((f"PAIR without {n}", without(n), both, 1, 64, 4, pair) for n in ("plain_in", "update", "out_a", "weight_a", "weight_b")),
        *((f"PLAIN without {n}", without(n), PLAIN, 1, 64, 4, null + "PLAIN needs plain_in, out_a and weight_a") for n in ("plain_in", "out_a", "weight_a")),
        ("no operation", every, 0, 1, 64, 4, null + "no operation"),
        ("TAP, which is another launcher's", every, TAP, 1, 64, 4, null + "no operation"),
        ("no streams", without("streams"), READ_A, 1, 64, 4, null + "null streams"),
        ("WRITE without update", without("update"), WRITE, 1, 64, 4, null + "WRITE needs an update"),
        *((f"SUM {what}", at, ops, 1, 64, 4, null + "SUM goes with WRITE and needs plain_in, 8-byte aligned") for what, at, ops in (
            ("without WRITE", every, SUM), ("without plain_in", without("plain_in"), WRITE | SUM), ("not aligned to 8", without(plain_in=260), WRITE | SUM))),
        *((f"READ_A without {n}", without(n), READ_A, 1, 64, 4, null + "READ_A needs out_a and weight_a") for n in ("out_a", "weight_a")),
        *((f"READ_B without {n}", without(n), READ_B, 1, 64, 4, null + "READ_B needs out_b and weight_b") for n in ("out_b", "weight_b")),
    ):
        yield what, at, ops, rows, d, status, message, 0


def refuse(program):
    memory, listed = b"\x5a" * 65536, list(refusals())
    calls = [call(at, EXACT, ops, rows, d, memory, null) for _, at, ops, rows, d, _, _, null in listed]
    for (what, *_, status, message, _), got in zip(listed, launch(program, 1, "ascending", calls)):
        if (got[0], got[1][0], got[3], got[4]) != (status, 0, message, memory):
            sys.exit(f"{what}: not refused as expected: status {got[0]} {got[3]!r}, {got[1][0]} launches")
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
    """A checkout with one changed byte in one file must not get past stage()."""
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
        cuda = folder / "cuda"
        try:
            stage(root, cuda)
        except ValueError as e:
            sys.exit(f"INVALID_CASE: {e}")
        refuse_source(folder)
        kernel = (cuda / KERNEL).read_text()

        prepared, frozen = {fill: {} for fill in (0xEE, 0x11)}, sha256()
        for name, (ops, d, rows, gains, _, _) in CASES.items():
            data = inputs(name)
            after = answer(ops, d, rows, gains, data)
            for fill in prepared:
                memory, at = image(data, fill)
                prepared[fill][name] = call(at, gains, ops, rows, d, memory), image(after, fill)[0]
                frozen.update(b"".join(prepared[fill][name]))
        print("ok oracle written before any build, SHA-256 of calls and answers", frozen.hexdigest())

        def compiled(output, *arguments):
            subprocess.run([*FLAGS, *(f"-I{cuda / x}" for x in ("kernels", "shim", "include")), *map(str, arguments), "-o", str(output)], check=True, timeout=120)

        def build(number, edits=()):
            text = kernel
            for old, new in edits:
                if text.count(old) != 1:
                    raise RuntimeError(f"{old!r} is in the kernel {text.count(old)} times")
                text = text.replace(old, new)
            source, program = cuda / f"kernels/build{number}.cu", folder / f"build{number}"
            source.write_text(text)
            compiled(program, f'-DK02_SOURCE="{source}"', HERE / "probe.cpp", *(folder / f"{unit}.o" for unit in UNITS))
            return program

        for name, path in UNITS.items():
            compiled(folder / f"{name}.o", "-c", EMU / path)

        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(build, i, edits) for i, edits in enumerate(((), FUSED, *([f[:2]] for f in FAULTS.values())))]
            programs = [job.result() for job in jobs]

        refuse(programs[0])
        bad = subprocess.run([programs[0], "1"], input=prepared[0xEE]["plain 2"][0], capture_output=True, timeout=60,
                             env=dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER="sideways"))
        if bad.returncode != -6 or bad.stdout or b"invalid block order" not in bad.stderr:
            sys.exit(f"an unknown block order was not refused: {bad.returncode} {bad.stderr!r}")
        print("ok an unknown block order stops the launch")

        wrong, orders, traces = compare(programs[0], prepared)
        if any(wrong):
            sys.exit(f"MISMATCH: {wrong}")
        up = [list(range(c[2])) for c in CASES.values()]
        if orders[0] != up or orders[2] != [o[::-1] for o in up] or any(o in (up[i], up[i][::-1]) for i, o in enumerate(orders[4]) if len(o) == 5):
            sys.exit(f"the block orders did not take effect: {orders}")
        if any(len({t[i] for t in traces}) != 3 for i in range(len(CASES))):
            sys.exit("the three orders did not enter the threads differently")
        for name, order in zip(CASES, orders[4]):
            print(f"ok {name}: {len(RUNS)} runs, every byte of memory; seeded blocks {order}")
        if any(compare(programs[1], prepared)[0]):
            sys.exit("a fused sum of squares changed a bit: the cases are not independent of it")
        print("ok the same bits with the sum of squares fused")
        for (what, (_, _, expected)), program in zip(FAULTS.items(), programs[2:]):
            wrong = compare(program, prepared, fault=True)[0]
            if any(w != expected for w in wrong):
                sys.exit(f"fault '{what}': expected {sorted(expected)}, got {[sorted(w) for w in wrong]}")
            print(f"ok fault found in {len(expected)} of {len(CASES)} cases, as predicted, in each run: {what}")
    print("K02: synthetic CPU cases only. No device parity and no production coverage.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
