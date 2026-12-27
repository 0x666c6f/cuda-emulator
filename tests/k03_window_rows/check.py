# SPDX-License-Identifier: Apache-2.0
"""K03 for a window of 2 to 4 rows: python3 -IB check.py SPARKPLUG_ROOT, or check.py --freeze for the predictions alone"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1]
sys.path.insert(0, str(HERE))
from oracle import EPILOGUES, G, K, N, Oracle, STRIDE, WINDOWS  # noqa: E402

KERNEL = "kernels/k03_linear.cu"
PINS = {
    "include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    "kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    "kernels/k03_batch.cu": "2f9f5f246f4ab7199482deaafdde73b78de466f807af6cd4b61f7ededa10ebf1",
    KERNEL: "7e4b3d789f3a46974a450074d8395391819084ea055fbc9a60ef8f87f5bc5fe6",
    "kernels/k03_linear.cuh": "b3883b421774d56895ffa6b07f4bae4e98afae70841450fc930a4cc00bf009ef",
    "kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    "shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
}
FROZEN = "f84524fb009bde6919467577dacc4dc329e2bf5c98466eafbd5473741acba8cd"
FLAGS = ["g++", "-std=c++17", "-O1", "-Wno-attributes", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off",
         "-DSPK_L2HINT_K03=0", "-DSPARKPLUG_EMU_INT_AS_FLOAT", *(f"-I{EMU / x}" for x in ("adapters/sparkplug", "emu", "emu/include"))]
# As CMakeLists.txt has them for sparkplug::cuda_emulator_races; neither the linker nor shared_races.cpp gets them.
RACES = ["-fsanitize=thread", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset", "-DSPARKPLUG_EMU_SHARED_RACES", "-g"]
UNITS = {"api": "emu/api.cpp", "core": "emu/cuda_emu.cpp", "runtime": "adapters/sparkplug/runtime.cpp"}
GUARD = 2048
HOWS = [("ascending", 1, 0xA5), ("descending", 2, 0x5A), ("seeded:17", 3, 0xA5), ("seeded:18", 4, 0x5A)]  # blocks, lanes, memory

# The declared schedule: a __syncwarp between the lanes' writes of a line of scales or zero points and the reads of each other's
# words, in both kernels. With four groups a range each line is written once a round, and a __syncthreads is before the next.
BEFORE_THE_READS = "        const uint32_t w0 = n0, w1 = n1;\n        if (g + 1u < g1) {"
DECLARED = [(BEFORE_THE_READS, BEFORE_THE_READS.replace("const", "__syncwarp(); const", 1), 2)]
# One edit each in a copy with the declared schedule: (name in oracle.py, old, new, the windows that run). `staged` is right for two rows.
FAULTS = {
    "rows 8 to 15 of a tile take the scales of rows 0 to 7": (
        "scale", "sh = bf16_to_f32(scl[(g & 3u) * 16u + 8u]);\n        const uint32_t a0", "sh = bf16_to_f32(scl[(g & 3u) * 16u]);\n        const uint32_t a0", (3,)),
    "every row subtracts the first row's sum": ("sum", "sd[mg * 4u + t]", "sd[g * 4u + t]", (3,)),
    "every row has the second row's exponents": (
        "unit", "fa = fe[mg * 2u], fb = __uint_as_float(__float_as_uint(fe[mg * 2u + 1u])",
        "fa = fe[(G + g) * 2u], fb = __uint_as_float(__float_as_uint(fe[(G + g) * 2u + 1u])", (3, "leak")),
    "rows 2 and 3 get the digits of rows 0 and 1": ("staged", "(uint64_t)(q * 2u * G + 2u * g)", "(uint64_t)(2u * g)", (2, 4)),
    "the column ranges are added from the last to the first": ("order", "((tl2 * KS + k) * (uint32_t)R + m)", "((tl2 * KS + KS - 1u - k) * (uint32_t)R + m)", (3,)),
}
# The first pair of accesses that the race check may name without the declared schedule, as lines of k03_linear.cu
ALONE_RACE = {(308, 296)}
WINDOW_RACE = {(508, 498), (498, 508), (509, 493), (493, 509)}


def launch_of(rows):
    """Rows, blocks, threads, bytes, ranges, rounds, whether it is the window's kernel."""
    if rows == 1:
        return [1, 96, 768, 4 * (70 * G + 24 * 80), 12, 1, 0]
    return [rows, 48, 768, 4 * ((rows + 1) // 2 * G * 64 + 6 * rows * G + 24 * (64 + 16 * rows)), 12, 2, 1]


class Call:
    """A call of the launcher: a window, or one row of it alone, with every byte of memory before and after."""

    def __init__(self, oracle, window, epilogue, alone=None):
        self.oracle, self.window, self.epilogue, self.alone = oracle, window, epilogue, alone
        self.rows = WINDOWS[window] if alone is None else 1
        self.name = (f"{self.rows} rows" if window != "leak" else "NaN window") + ("" if alone is None else f", row {alone} alone") + f", {epilogue}"

    def own(self, rows):
        return rows if self.alone is None else rows[self.alone:self.alone + 1]

    def memory(self, fill, y=None):
        """Offsets of weight, x, add and y, and memory; without `y` as it is before the call."""
        width, pad = EPILOGUES[self.epilogue][1], bytes([fill])
        size, at, parts = GUARD, [], [pad * GUARD]
        x, add = self.own(self.oracle.x[self.window]), self.own(self.oracle.add[:WINDOWS[self.window]])
        for cells in (self.oracle.weight, b"".join(x), b"".join(add), pad * (self.rows * N * width) if y is None else y):
            at.append(size)
            parts += cells, pad * (GUARD + -len(cells) % 128)
            size += len(cells) + len(parts[-1])
        return at, b"".join(parts)

    def sent(self, fill, rows=None, off=0):
        at, memory = self.memory(fill)
        at[3] += off
        return struct.pack("<4q2Q5I4x", *at, STRIDE, len(self.oracle.weight), N, K, rows or self.rows, EPILOGUES[self.epilogue][0], len(memory)) + memory

    def y(self, fault=None):
        return b"".join(self.own(self.oracle.y(self.window, self.epilogue, fault)))


def calls(oracle):
    """All windows, and the rows of each alone."""
    windows = [Call(oracle, w, e) for w in (2, 3, 4) for e in EPILOGUES] + [Call(oracle, "leak", "f32")]
    return windows, {c: [Call(oracle, c.window, c.epilogue, m) for m in range(c.rows)] for c in windows}


def prepare():
    oracle = Oracle()
    digest = sha256(repr((DECLARED, FAULTS, sorted(ALONE_RACE), sorted(WINDOW_RACE), [launch_of(r) for r in (1, 2, 3, 4)])).encode())
    windows, alone = calls(oracle)
    for call in windows:
        for one in (call, *alone[call]):
            digest.update(one.name.encode() + one.sent(0xA5) + one.y())
    for fault, _, _, on in FAULTS.values():
        for window in on:
            digest.update(Call(oracle, window, "f32").y(fault if window != 2 else None))
    print(f"ok predictions: {digest.hexdigest()}; the FP32 sums are within {oracle.worst:.1e} of FP64 ones")
    return oracle, windows, alone, digest.hexdigest()


# --- runs ---------------------------------------------------------------------------------------------------------------------
HEAD = struct.Struct("<i9I2Q256s")


def execute(program, how, sent):
    return subprocess.run([program, str(how[1])], input=sent, capture_output=True, env=dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER=how[0]), timeout=240)


def launch(program, how, sent):
    done = execute(program, how, sent)
    if done.returncode or done.stderr or len(done.stdout) != HEAD.size + len(sent) - 72:
        raise RuntimeError(f"{program.name}: exit {done.returncode}, {len(done.stdout)} bytes, {done.stderr[:300]!r}")
    status, launches, *shape, _, trace, checked, message = HEAD.unpack_from(done.stdout)
    return [status, message.rstrip(b"\0").decode(), launches, shape], trace, checked, done.stdout[HEAD.size:]


def run(program, call, how):
    """Y of one call. The launch must be the predicted one, and everything but Y unchanged."""
    head, trace, checked, memory = launch(program, how, call.sent(how[2]))
    if head != [0, "", 1, launch_of(call.rows)]:
        raise RuntimeError(f"{program.name}, {call.name}: status, message, launches, launch {head}")
    at = call.memory(how[2])[0][3]
    y = memory[at:at + call.rows * N * EPILOGUES[call.epilogue][1]]
    if memory != call.memory(how[2], y)[1]:
        raise RuntimeError(f"{program.name}, {call.name}: a byte outside of Y has changed")
    return y, trace, checked


def wrong(call, y, want):
    """The number of values of each row that are not as expected. Any NaN is as good as another."""
    width = EPILOGUES[call.epilogue][1]
    kind = "<%df" % N if width == 4 else "<%dH" % N
    counts = []
    for r in range(0, len(want), N * width):
        a, b = y[r:r + N * width], want[r:r + N * width]
        same = lambda p, q: p == q or width == 4 and p != p and q != q
        counts.append(0 if a == b else sum(not same(p, q) for p, q in zip(struct.unpack(kind, a), struct.unpack(kind, b))))
        if width == 4 and not counts[-1] and a != b and all(p == p for p in struct.unpack(kind, a)):
            counts[-1] = N  # a zero of the other sign
    return counts


def race(program, call, how):
    """The two lines that the race check names."""
    done = execute(program, how, call.sent(how[2]))
    found = re.search(r"a data race in shared memory .* orders this \w+ \(code (0x\w+)\) and the \w+ \(code (0x\w+)\)", done.stderr.decode())
    if done.returncode != -6 or done.stdout or not found:
        raise RuntimeError(f"{program.name}, {call.name}: exit {done.returncode}, {done.stderr[:300]!r}")
    lines = []
    for code in found.groups():
        text = subprocess.run(["addr2line", "-i", "-e", program, code], capture_output=True, text=True, check=True).stdout
        lines.append(int(re.search(r"k03_linear\.cu:(\d+)", text)[1]))
    return tuple(lines)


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


def expect(what, ok):
    if not ok:
        sys.exit(f"NOT AS PREDICTED: {what}")


def main(root):
    with tempfile.TemporaryDirectory(prefix="k03-") as directory:
        folder = Path(directory)
        try:
            stage(root, folder / "cuda")
        except ValueError as e:
            sys.exit(f"INVALID_CASE: {e}")
        refuse_source(folder)
        oracle, windows, alone, digest = prepare()
        expect("the predictions are not the frozen ones", digest == FROZEN)

        def compiled(output, *arguments):
            subprocess.run([*FLAGS, *map(str, arguments), *(f"-I{folder / 'cuda' / x}" for x in ("kernels", "shim", "include")), "-o", str(output)], check=True, timeout=300)
            return output

        def kernel(name, edits, options=()):
            """The probe's object with a copy of the kernel file, edited."""
            text = (folder / "cuda" / KERNEL).read_text()
            for old, new, count in edits:
                if text.count(old) != count or old.count("\n") != new.count("\n"):
                    raise RuntimeError(f"{old!r} is in {KERNEL} {text.count(old)} times")
                text = text.replace(old, new)
            (folder / name).mkdir()
            (folder / name / "k03_linear.cu").write_text(text)
            return compiled(folder / name / "probe.o", f"-I{folder / name}", *options, "-c", HERE / "probe.cpp")

        sources = {name: [EMU / path] for name, path in UNITS.items()}
        sources["selector"] = ["-USPARKPLUG_EMU_INT_AS_FLOAT", "-x", "c++", "-include", HERE.parent / "k03_batch_selector.h", "/dev/null"]
        faulty = {what: [*DECLARED, (old, new, 1)] for what, (_, old, new, _) in FAULTS.items()}
        with ThreadPoolExecutor(8) as pool:
            jobs = {"unchanged": pool.submit(kernel, "unchanged", ()), "declared": pool.submit(kernel, "declared", DECLARED)}
            jobs.update({what: pool.submit(kernel, f"fault{i}", edits) for i, (what, edits) in enumerate(faulty.items())})
            checked = {"unchanged": pool.submit(kernel, "unchanged-checked", (), RACES), "declared": pool.submit(kernel, "declared-checked", DECLARED, RACES)}
            plain = [pool.submit(compiled, folder / f"{n}.o", "-c", *s) for n, s in sources.items()]
            races = [pool.submit(compiled, folder / f"{n}-checked.o", *RACES, "-c", *s) for n, s in sources.items()]
            races.append(pool.submit(compiled, folder / "shared_races.o", "-c", EMU / "emu/shared_races.cpp"))
            link = lambda job, units: compiled(job.result().with_name("probe"), job.result(), *(u.result() for u in units))
            programs = {name: link(job, plain) for name, job in jobs.items()}
            checked = {name: link(job, races) for name, job in checked.items()}

            # The launcher
            five = next(c for c in windows if (c.window, c.epilogue) == (4, "f32"))
            head, _, _, memory = launch(programs["unchanged"], HOWS[0], five.sent(0xA5, 5))
            expect(f"five rows: {head}", head == [2, "the batch kernels are not here", 0, [0] * 7] and memory == five.sent(0xA5)[72:])
            head, _, _, memory = launch(programs["unchanged"], HOWS[0], five.sent(0xA5, off=4))
            aligned = "K03: a tile must be 8-byte aligned, every other buffer to a pair of its elements"
            expect(f"Y off its alignment: {head}", head == [4, aligned, 0, [0] * 7] and memory == five.sent(0xA5)[72:])
            done = execute(programs["unchanged"], ("sideways", 1), five.sent(0xA5))
            expect(f"an unknown order of blocks: {done.stderr[:200]!r}", done.returncode and b"invalid block order" in done.stderr and not done.stdout)
            print("ok launcher: refused before a launch are five rows (they are for the batch kernels, which are not here), Y off its alignment, and an unknown order of blocks")

            hows = lambda call: HOWS if call.epilogue == "f32" else [HOWS[list(EPILOGUES).index(call.epilogue) % 4]]

            def ordinary(program, call):
                return [pool.submit(run, programs[program], call, how) for how in hows(call)]

            # 1. Ordinary runs of the unchanged kernels
            ones = {c: [ordinary("unchanged", one) for one in alone[c]] for c in windows}
            before = {c: ordinary("unchanged", c) for c in windows}
            after = {c: ordinary("declared", c) for c in windows}
            count = 0
            for c in windows:
                for one, runs in zip(alone[c], ones[c]):
                    results = [job.result() for job in runs]
                    expect(f"unchanged, {one.name}", all(wrong(one, y, one.y()) == [0] for y, _, _ in results))
                    expect(f"unchanged, {one.name}: the same order of threads twice", len({trace for _, trace, _ in results}) == len(results))
                    count += len(results)
            print(f"ok ordinary, unchanged k_linear_u4: {count} launches of one row, every byte as predicted")
            for c in windows:
                found = [wrong(c, job.result()[0], c.y()) for job in before[c]]
                finite = [[n for m, n in enumerate(rows) if (c.window, m) != ("leak", 1)] for rows in found]
                expect(f"unchanged, {c.name}: {found}", all(map(all, finite)))
                print(f"FINDING ordinary, unchanged k_linear_u4_rows, {c.name}: every row is wrong, in {min(map(min, finite))} to {max(map(max, finite))} of {N} values")

            # 2. The race check
            for how in HOWS[:2]:
                stops = {c: pool.submit(race, checked["unchanged"], c, how) for c in (alone[five][0], *(w for w in windows if w.epilogue == "f32" and w.window != "leak"))}
                for c, job in stops.items():
                    lines = job.result()
                    expect(f"race check, unchanged, {c.name}: {lines}", lines in (ALONE_RACE if c.rows == 1 else WINDOW_RACE))
                    print(f"FINDING race check, unchanged, {c.name}, seed {how[1]}: stopped at line {lines[0]} against line {lines[1]}")

            # 3. The declared schedule
            count = 0
            for c in windows:
                width = EPILOGUES[c.epilogue][1]
                for i, job in enumerate(after[c]):
                    y, count = job.result()[0], count + 1
                    expect(f"declared, {c.name}", wrong(c, y, c.y()) == [0] * c.rows)
                    for m, runs in enumerate(ones[c]):
                        row = runs[i].result()[0]
                        expect(f"declared, {c.name}: row {m} is not the row alone", wrong(alone[c][m], y[m * N * width:(m + 1) * N * width], row) == [0])
            print(f"ok CONTROL, declared schedule: {count} launches of a window, every byte as predicted, each row as the unchanged k_linear_u4 has it alone")
            clean = {c: pool.submit(run, checked["declared"], c, HOWS[1]) for c in (alone[five][0], *(w for w in windows if w.epilogue == "f32"))}
            for c, job in clean.items():
                y, _, accesses = job.result()
                expect(f"race check, declared, {c.name}", wrong(c, y, c.y()) == [0] * c.rows and accesses > 0)
                print(f"ok CONTROL, declared schedule, race check, {c.name}: no race in {accesses} accesses, every byte as predicted")

            # 4. Faults
            later = {(what, w): [pool.submit(run, programs[what], Call(oracle, w, "f32"), how) for how in HOWS[1:3]] for what, fault in FAULTS.items() for w in fault[3]}
            for what, (fault, _, _, on) in FAULTS.items():
                found = []
                for window in on:
                    call = Call(oracle, window, "f32")
                    predicted = call.y(fault if window != 2 else None)
                    for job in later[what, window]:
                        expect(f"fault '{what}', {call.name}", wrong(call, job.result()[0], predicted) == [0] * call.rows)
                    found.append(f"{call.name}: {wrong(call, predicted, call.y())} wrong")
                print(f"ok fault, all as predicted: {what}. {'; '.join(found)}")
    print("The Sparkplug rows stay open: the unchanged window kernel passes in no run. No device parity and no production coverage.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--freeze":
        prepare()
    else:
        main(Path(sys.argv[1]).resolve())
