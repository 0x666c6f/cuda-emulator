# SPDX-License-Identifier: Apache-2.0
"""K04's prefill in more than one slab: python3 -IB check.py SPARKPLUG_ROOT, or check.py --freeze for the oracle alone"""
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
KERNEL = "kernels/k03_linear.cu"
PINS = {
    "include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    "kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    KERNEL: "7e4b3d789f3a46974a450074d8395391819084ea055fbc9a60ef8f87f5bc5fe6",
    "kernels/k03_linear.cuh": "b3883b421774d56895ffa6b07f4bae4e98afae70841450fc930a4cc00bf009ef",
    "kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    "shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
}
FLAGS = ["g++", "-std=c++17", "-O2", "-Wno-attributes", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off",
         "-DSPK_L2HINT_K03=0", "-DSPARKPLUG_EMU_INT_AS_FLOAT", *(f"-I{EMU / x}" for x in ("adapters/sparkplug", "emu", "emu/include"))]
UNITS = {"api": "emu/api.cpp", "core": "emu/cuda_emu.cpp", "runtime": "adapters/sparkplug/runtime.cpp"}
# The two calls of tests/prefill.rs: K: (rows, grid). A block takes 144 rows, and a slab as many blocks as have 6 MiB of
# activations, or one. Rows 432 to 499 are the short fourth slab, rows 1008 to 1099 the only block of the second.
N = 32
CASES = {12288: (500, [1, 1, 4]), 3072: (1100, [7, 1, 2])}
RUNS = [("ascending", 1, 0xA5), ("descending", 2, 0x5A), ("seeded:17", 3, 0xA5), ("seeded:18", 4, 0x5A)]
GUARD = 2048


def upto(end):
    return lambda row: row if row < end else None


def again(rows):
    return lambda row: row % rows


# fault: (old text, new text, {K: (grid, which row's answer is stored in a row; None is a row that nobody writes)})
FAULTS = {
    "the kernel does not count the slabs before its own": (
        "(blockIdx.z * p.slab + blockIdx.x)", "blockIdx.x", {12288: ([1, 1, 4], upto(144)), 3072: ([7, 1, 2], upto(1008))}),
    "the kernel takes every slab for seven blocks": (
        "(blockIdx.z * p.slab + blockIdx.x)", "(blockIdx.z * 7u + blockIdx.x)", {12288: ([1, 1, 4], upto(144)), 3072: ([7, 1, 2], upto(1100))}),
    "every slab reads the first one's activations": (
        "(uint64_t)(m0 + (in ? r : 0u))", "(uint64_t)(blockIdx.x * kGemmRows + (in ? r : 0u))", {12288: ([1, 1, 4], again(144)), 3072: ([7, 1, 2], again(1008))}),
    "the last four rows are no batch of eight": (
        "(min(kGemmRows, p.m - m0) + 7u) / 8u", "min(kGemmRows, p.m - m0) / 8u", {12288: ([1, 1, 4], upto(496)), 3072: ([7, 1, 2], upto(1096))}),
    "the launcher drops a slab that is not full": (
        "(blocks + p.slab - 1u) / p.slab)", "blocks / p.slab)", {12288: ([1, 1, 4], upto(500)), 3072: ([7, 1, 1], upto(1008))}),
    "the launcher drops a block that is not full": (
        "(rows + kGemmRows - 1u) / kGemmRows", "rows / kGemmRows", {12288: ([1, 1, 3], upto(432)), 3072: ([7, 1, 1], upto(1008))}),
    "the launcher puts everything in one slab": (
        "min(blocks, max(fit, 1u))", "blocks", {12288: ([4, 1, 1], upto(500)), 3072: ([8, 1, 1], upto(1100))}),
}
AHEAD = "the lanes of a warp do not meet before they read its scratch"


# --- synthetic calls and the oracle: one value after the other, no threads, no kernel code -------------------------------------
def bf16(x):
    """The bits of a number that BF16 holds exactly."""
    high, low = divmod(struct.unpack("<I", struct.pack("<f", x))[0], 65536)
    assert not low
    return high


def matrix(k):
    """INT4 codes, 16 rows a tile, in the order of the tensor core's operands; then scales and zero points per 32 columns.
    The stored bytes, the stride, and the weights in units of 2^-12."""
    rng, groups = random.Random(k), k // 32
    draw = lambda values, count: [rng.choices(values, k=count) for _ in range(N)]
    codes, scales, zeros = draw(range(16), k), draw(range(1, 4), groups), draw(range(16), groups)
    stride = -(-groups * 296 // 128) * 128
    out = bytearray(N // 16 * stride)
    for i, row in enumerate(codes):
        tile, r = i // 16 * stride, i % 16
        for c, code in enumerate(row):
            element = c % 2 + 2 * (r // 8) + 4 * (c // 8 % 2)
            out[tile + (c // 16 * 32 + r % 8 * 4 + c % 8 // 2) * 4 + element // 2] |= code << element % 2 * 4
        for g in range(groups):
            struct.pack_into("<H", out, tile + groups * 256 + 32 * g + 2 * r, bf16(scales[i][g] / 4096))
            out[tile + groups * 288 + 8 * g + r // 2] |= zeros[i][g] << r % 2 * 4
    return bytes(out), stride, [[scales[i][c // 32] * (code - zeros[i][c // 32]) for c, code in enumerate(row)] for i, row in enumerate(codes)]


class Case:
    """What is sent for one K, and what every byte of memory is after it."""

    def __init__(self, k):
        self.k, (self.rows, self.grid) = k, CASES[k]
        weight, self.stride, weights = matrix(k)
        rng = random.Random(-k)
        x = [rng.choices(range(-63, 64), k=k) for _ in range(self.rows)]
        # Below 2^24 units each partial sum is a binary32, whatever the order.
        assert max(sum(map(abs, w)) for w in weights) * 63 < 2 ** 24
        self.answers = [struct.pack(f"<{N}f", *(sum(map(mul, w, row)) / 4096 for w in weights)) for row in x]
        # A row that is missing or another row's must show.
        assert len({*self.answers, bytes([0xA5]) * N * 4, bytes([0x5A]) * N * 4}) == self.rows + 2
        bits = {v: struct.pack("<H", bf16(v)) for v in range(-63, 64)}
        add = b"".join(struct.pack("<H", rng.randrange(0x3F80, 0x4080)) for _ in range(self.rows * N))  # F32 does not add it
        self.buffers = weight, b"".join(bits[v] for row in x for v in row), add

    def memory(self, fill, source=None):
        """Offsets of the buffers and memory: before the call, or after it if row r has the answer of row source(r)."""
        pad, at, parts = bytes([fill]), [], [bytes([fill]) * GUARD]
        size = GUARD
        blank = pad * N * 4
        rows = [blank if source is None or source(r) is None else self.answers[source(r)] for r in range(self.rows)]
        for cells in (*self.buffers, b"".join(rows)):
            at.append(size)
            parts += cells, pad * (GUARD + -len(cells) % 128)
            size += len(cells) + len(parts[-1])
        return at, b"".join(parts)

    def sent(self, fill, off=0):
        at, memory = self.memory(fill)
        return struct.pack("<4q2Q4I", *at[:3], at[3] + off, self.stride, len(self.buffers[0]), N, self.k, self.rows, len(memory)) + memory


def prepare():
    with ThreadPoolExecutor(2) as pool:
        cases = dict(zip(CASES, pool.map(Case, CASES)))
    calls, faults = sha256(), sha256()
    for k, case in cases.items():
        for fill in (0xA5, 0x5A):
            calls.update(case.sent(fill) + case.memory(fill, upto(case.rows))[1])
            for what, (old, new, expected) in FAULTS.items():
                grid, source = expected[k]
                faults.update(repr((what, old, new, k, grid)).encode() + case.memory(fill, source)[1])
    print("ok written before any build, SHA-256: calls and answers", calls.hexdigest())
    print("ok written before any build, SHA-256: grids and memory of the faults", faults.hexdigest())
    return cases


# --- runs ---------------------------------------------------------------------------------------------------------------------
HEAD = struct.Struct("<i24IQ256s")


def execute(program, seed, order, sent):
    return subprocess.run([program, str(seed)], input=sent, capture_output=True, env=dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER=order), timeout=240)


def launch(program, seed, order, sent):
    """Status, message, what the probe saw, the order of the blocks, the trace of the threads, memory."""
    done = execute(program, seed, order, sent)
    if done.returncode or done.stderr or len(done.stdout) != HEAD.size + len(sent) - 64:
        raise RuntimeError(f"{program.name}: exit {done.returncode}, {len(done.stdout)} bytes, {done.stderr[:200]!r}")
    status, *seen, trace, message = HEAD.unpack_from(done.stdout)
    return status, message.rstrip(b"\0").decode(), seen[:7], tuple(seen[8:8 + seen[7]]), trace, done.stdout[HEAD.size:]


def run(program, case, how, grid):
    """One call that must launch this grid. The order, the trace, and memory."""
    order, seed, fill = how
    *head, blocks, trace, memory = launch(program, seed, order, case.sent(fill))
    if head != [0, "", [1, *grid, 512, 79872, 1]]:
        raise RuntimeError(f"{program.name}, K {case.k}: expected grid {grid}, got status, message, launch {head}")
    return blocks, trace, memory


def differ(case, got, want):
    """Rows of Y that are not the expected ones, and whether anything else differs."""
    at = case.memory(0)[0][3]
    rows = [r for r in range(case.rows) if got[at + r * N * 4:at + (r + 1) * N * 4] != want[at + r * N * 4:at + (r + 1) * N * 4]]
    end = at + case.rows * N * 4
    return rows, (got[:at], got[end:]) != (want[:at], want[end:])


def refuse(program, case):
    sent = case.sent(0xA5, 4)
    status, message, seen, _, _, memory = launch(program, 1, "ascending", sent)
    if (status, seen[0], message, memory) != (4, 0, "K04: a tile must be 8-byte aligned, every other buffer to a pair of its elements", sent[64:]):
        sys.exit(f"y 4 bytes off: not refused as expected: status {status} {message!r}, {seen[0]} launches")
    bad = execute(program, 1, "sideways", case.sent(0xA5))
    if bad.returncode != -6 or bad.stdout or b"invalid block order" not in bad.stderr:
        sys.exit(f"an unknown block order was not refused: {bad.returncode} {bad.stderr[:200]!r}")
    print("ok y 4 bytes off is refused before a launch, no byte written; an unknown block order stops the launch")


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
    with tempfile.TemporaryDirectory(prefix="k04-") as directory:
        folder = Path(directory)
        try:
            stage(root, folder / "cuda")
        except ValueError as e:
            sys.exit(f"INVALID_CASE: {e}")
        refuse_source(folder)
        cases = prepare()

        def compiled(cuda, output, *arguments):
            subprocess.run([*FLAGS, *(f"-I{cuda / x}" for x in ("kernels", "shim", "include")), *map(str, arguments), "-o", str(output)], check=True, timeout=300)
            return output

        def faulty(number, old, new):
            """The kernel's object from a copy of the files with one edit."""
            cuda = folder / f"fault{number}"
            stage(root, cuda)
            text = (cuda / KERNEL).read_text()
            if text.count(old) != 1:
                raise RuntimeError(f"{old!r} is in {KERNEL} {text.count(old)} times")
            (cuda / KERNEL).write_text(text.replace(old, new))
            return compiled(cuda, cuda / "probe.o", "-c", HERE / "probe.cpp")

        with ThreadPoolExecutor(8) as pool:
            cuda = folder / "cuda"
            kernel = pool.submit(compiled, cuda, folder / "probe.o", "-c", HERE / "probe.cpp")
            ahead = pool.submit(compiled, cuda, folder / "ahead.o", "-c", "-DLANES_RUN_AHEAD", HERE / "probe.cpp")
            edited = [pool.submit(faulty, i, *fault[:2]) for i, fault in enumerate(FAULTS.values())]
            units = list(pool.map(lambda u: compiled(cuda, folder / f"{u[0]}.o", "-c", EMU / u[1]), UNITS.items()))
            program = compiled(cuda, folder / "probe", kernel.result(), *units)
            ahead = compiled(cuda, folder / "ahead", ahead.result(), *units)
            faults = [compiled(cuda, folder / f"probe{i}", job.result(), *units) for i, job in enumerate(edited)]

            refuse(program, cases[3072])
            jobs = {k: [pool.submit(run, program, case, how, case.grid) for how in RUNS] for k, case in cases.items()}
            for k, case in cases.items():
                count, orders, traces = case.grid[0] * case.grid[2], [], set()
                for how, job in zip(RUNS, jobs[k]):
                    blocks, trace, memory = job.result()
                    if memory != (want := case.memory(how[2], upto(case.rows))[1]):
                        sys.exit(f"MISMATCH: K {k}, {how}: rows, anything else: {differ(case, memory, want)}")
                    orders.append(blocks)
                    traces.add(trace)
                if orders[:2] != [tuple(range(count)), tuple(range(count))[::-1]] or any(sorted(o) != list(range(count)) for o in orders):
                    sys.exit(f"K {k}: the block orders did not take effect: {orders}")
                if len(traces) != len(RUNS):
                    sys.exit(f"K {k}: the runs did not enter the threads differently")
                print(f"ok K {k}, {case.rows} rows: grid {case.grid}, {len(RUNS)} runs, every byte of memory")

            jobs = {k: [pool.submit(run, ahead, case, how, case.grid) for how in RUNS[1:3]] for k, case in cases.items()}
            later = {(i, k): [pool.submit(run, faults[i], cases[k], how, fault[2][k][0]) for how in RUNS[1:3]]
                     for i, fault in enumerate(FAULTS.values()) for k in CASES}
            for k, case in cases.items():
                for how, job in zip(RUNS[1:3], jobs[k]):
                    rows, other = differ(case, job.result()[2], case.memory(how[2], upto(case.rows))[1])
                    if not rows or other:
                        sys.exit(f"without the meeting of the lanes, K {k}: {len(rows)} rows are wrong, anything else: {other}")
            print(f"ok control: both calls are wrong if {AHEAD}")
            for i, (what, (_, _, expected)) in enumerate(FAULTS.items()):
                found = []
                for k, case in cases.items():
                    grid, source = expected[k]
                    for how, job in zip(RUNS[1:3], later[i, k]):
                        if (memory := job.result()[2]) != (want := case.memory(how[2], source)[1]):
                            sys.exit(f"fault '{what}', K {k}: not the predicted memory: rows, anything else: {differ(case, memory, want)}")
                    wrong = [r for r in range(case.rows) if source(r) != r]
                    found.append(f"K {k}: " + (f"rows {wrong[0]} to {wrong[-1]}" if wrong else "Y is right") + (f", grid {grid}" if grid != case.grid else ""))
                print(f"ok fault, all as predicted: {what}. {'; '.join(found)}")
    print("K04 in more than one slab: two synthetic CPU cases. No device parity and no production coverage.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--freeze":
        prepare()
    else:
        main(Path(sys.argv[1]).resolve())
