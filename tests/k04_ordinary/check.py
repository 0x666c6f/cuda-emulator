# SPDX-License-Identifier: Apache-2.0
"""K04's prefill on the inputs of Sparkplug's own tests: python3 -IB check.py SPARKPLUG_ROOT, or check.py --freeze for the oracle alone"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "k04_slabs"))
import check as slabs  # its pinned files, build flags and process handling

INT4, MXFP8, BF16 = range(3)
NAMES = "INT4", "MXFP8", "BF16"
BF, RELU2, ADD, WHT64, F32, HALF = range(6)  # SPK_EPI_*
EPILOGUES = "bf16", "relu2", "add", "wht64", "f32", "half"
SIGNS, GUARD = 0x9E3779B97F4A7C15, 2048
DIGESTS = {
    "calls and answers": "af2cecd433f41585ac441147b2664293a355328a1463503fae6e7bf0c942075b",
    "grids and memory of the faults": "a852a9a88ad51b06fe8ad61c735c36bb99e7174bb3102a339dbc9a1983e8dda2",
}
ROWS = 9, 16, 71, 72, 73, 143, 144, 145
EDGES = F32, BF, ADD, HALF, WHT64
# (format, N, K, rows): (epilogues, runs). tests/prefill.rs has the shapes.
SHAPES = {
    **{(INT4, 384, 96, m): ((F32, BF, WHT64), 4) for m in ROWS},
    **{(MXFP8, 16, 224, m): ((F32, BF), 4) for m in ROWS},
    **{(f, 1088, 608, 205): (EDGES, 2) for f in (INT4, MXFP8, BF16)},
    (INT4, 3072, 1536, 100): ((F32,), 2),
    (MXFP8, 768, 3072, 100): ((WHT64,), 2),
}


def small(m):
    return INT4, 384, 96, m


def tiny(m):
    return MXFP8, 16, 224, m


def edges(f):
    return f, 1088, 608, 205


# What is wrong: (its number in oracle.cpp, old text, new text, calls)
FAULTS = {
    "a tail of 32 columns is not staged": (
        1, "c * 64u + 2u * lane < kw)", "c * 64u + 2u * lane < (kw & ~63u))", [(small(9), F32), (tiny(9), F32), (edges(BF16), HALF)]),
    "every block reads the first one's activations": (
        2, "(uint64_t)(m0 + (in ? r : 0u))", "(uint64_t)(in ? r : 0u)", [(small(144), BF), (small(145), BF), (tiny(145), F32)]),
    "a line of scales that ends past the array is not read": (
        3, "nl * 32u + lane < G * 8u", "nl * 32u + 31u < G * 8u", [(edges(INT4), F32), (edges(INT4), BF)]),
    "the upper rows of a tile take the scales of the lower": (
        4, "e_hi = sc[8]", "e_hi = sc[0]", [(tiny(9), F32), (edges(MXFP8), WHT64)]),
    "raw weights of columns 24 to 31 are those of 16 to 23": (
        5, "n[6] = __ldg(l + 12)", "n[6] = __ldg(l + 8)", [(edges(BF16), F32), (edges(BF16), ADD)]),
    "the launcher drops a tile group that is not full": (
        6, "(tiles + kGemmW - 1u) / kGemmW", "tiles / kGemmW", [(small(16), F32), (edges(BF16), WHT64)]),
    "the rotation subtracts the wrong way round": (
        7, "upper ? pb - b : b + pb", "upper ? b - pb : b + pb", [(small(73), WHT64), (edges(MXFP8), WHT64)]),
    "two pairs of outputs change places": (
        8, "make_uint2(got, hi) :", "make_uint2(hi, got) :", [(small(9), BF), (edges(BF16), HALF)]),
    "the addends are the first ones of the tile": (
        9, "*(const uint2*)(p.add + to)", "*(const uint2*)(p.add + at)", [(edges(INT4), ADD), (edges(BF16), ADD)]),
    "the second 72 rows go over the first": (
        10, "m0 + rd * kGemmRedRows + rr,", "m0 + rr,", [(small(72), WHT64), (small(73), WHT64), (small(145), WHT64)]),
    "a last batch that is not full is dropped": (
        11, "(min(kGemmRows, p.m - m0) + 7u) / 8u", "min(kGemmRows, p.m - m0) / 8u",
        [(small(16), F32), (small(9), F32), (small(71), WHT64), (small(73), WHT64), (small(145), BF), (edges(MXFP8), F32)]),
}
# From the probe of k04_slabs, which knows one format and one epilogue
PROBE = [
    ("  uint64_t stride, weight_bytes;\n  uint32_t n, k, rows, bytes;", "  uint64_t stride, weight_bytes, sub_offsets[4], signs;\n  uint32_t format, epilogue, n, k, rows, bytes;"),
    ("sizeof(Call) == 64", "sizeof(Call) == 112"),
    ("a.w.format = SPK_FMT_INT4G32_T16,", "a.w.format = c.format, memcpy(a.w.sub_offsets, c.sub_offsets, sizeof c.sub_offsets), a.wht_sign_mask = c.signs,"),
    ("a.epilogue = SPK_EPI_F32", "a.epilogue = c.epilogue"),
]
CALL = struct.Struct("<4q7Q6I")


def replaced(text, edits, what):
    for old, new in edits:
        if text.count(old) != 1:
            raise RuntimeError(f"{old!r} is in {what} {text.count(old)} times")
        text = text.replace(old, new)
    return text


def title(shape, epilogue):
    f, n, k, rows = shape
    return f"{NAMES[f]} {n} x {k}, {rows} rows, {EPILOGUES[epilogue]}"


# --- calls and what memory is after them ------------------------------------------------------------------------------------------
class Shape:
    def __init__(self, oracle, folder, number, shape):
        self.shape, (self.epilogues, self.runs) = shape, SHAPES[shape]
        prefix = str(folder / f"case{number}")
        faults = [(e, fault[0]) for fault in FAULTS.values() for s, e in fault[3] if s == shape]
        asked = [f"{e}:0:0" for e in self.epilogues] + [f"{e}:{number}:{fill}" for e, number in faults for fill in (0xA5, 0x5A)]
        done = subprocess.run([oracle, *map(str, shape), prefix, *asked], check=True, capture_output=True, text=True, timeout=120)
        read = lambda end: Path(f"{prefix}.{end}").read_bytes()
        # tests/prefill.rs: the largest relative error of a row against the reference backend
        self.errors = {e: float(line.split()[1]) for e, line in zip(self.epilogues, done.stdout.splitlines())}
        if any(not error <= (1e-5 if e == F32 else 2e-3) for e, error in self.errors.items()):
            sys.exit(f"{shape}: the answers miss the bound of the Sparkplug test: {self.errors}")
        self.buffers = [read(end) for end in ("w", "x", "add")]
        self.answers = {(e, 0): read(f"{e}:0:0.y") for e in self.epilogues}
        self.answers.update({(e, number, fill): read(f"{e}:{number}:{fill}.y") for e, number in faults for fill in (0xA5, 0x5A)})

    def grid(self, fault=0):
        _, n, _, rows = self.shape
        return [-(-rows // 144), n // 256 if fault == 6 else -(-n // 256), 1]

    def size(self, epilogue):
        return self.shape[1] * self.shape[3] * (4 if epilogue == F32 else 2)

    def memory(self, epilogue, fill, y=None):
        """The offsets of weights, activations, addends and output, and all bytes; without `y` before the call."""
        at, out = [], bytearray([fill]) * GUARD
        for cells in (*self.buffers, bytes([fill]) * self.size(epilogue) if y is None else y):
            at.append(len(out))
            out += cells + bytes([fill]) * (GUARD + -len(cells) % 128)
        return at, bytes(out)

    def sent(self, epilogue, fill):
        f, n, k, rows = self.shape
        groups = k // 32
        code, stride, offsets = [(16, groups * 296, [0, groups * 256, groups * 288, 0]), (17, groups * 528, [0, groups * 512, 0, 0]), (1, 0, [0] * 4)][f]
        at, memory = self.memory(epilogue, fill)
        return CALL.pack(*at, -(-stride // 128) * 128, len(self.buffers[0]), *offsets, SIGNS, code, epilogue, n, k, rows, len(memory)) + memory

    def after(self, epilogue, fill, fault=0):
        return self.memory(epilogue, fill, self.answers[(epilogue, fault, fill) if fault else (epilogue, 0)])[1]


def prepare(folder):
    """The oracle's shapes, whose digests must be the frozen ones."""
    oracle = folder / "oracle"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", HERE / "oracle.cpp", "-o", oracle], check=True, timeout=120)
    with ThreadPoolExecutor(8) as pool:
        shapes = dict(zip(SHAPES, pool.map(lambda a: Shape(oracle, folder, *a), enumerate(SHAPES))))
    calls, faults = sha256(), sha256()
    for shape in shapes.values():
        for e in shape.epilogues:
            calls.update(repr(shape.grid()).encode() + shape.sent(e, 0xA5) + shape.after(e, 0xA5))
    for what, (number, old, new, tried) in FAULTS.items():
        for shape, e in tried:
            for fill in (0xA5, 0x5A):
                faults.update(repr((what, old, new, shape, e, shapes[shape].grid(number))).encode() + shapes[shape].after(e, fill, number))
    for (what, frozen), found in zip(DIGESTS.items(), (calls.hexdigest(), faults.hexdigest())):
        print(f"{'ok' if found == frozen else 'NOT THE FROZEN ONE'} SHA-256 of {what}: {found}")
    return shapes, [calls.hexdigest(), faults.hexdigest()] == list(DIGESTS.values())


# --- runs -------------------------------------------------------------------------------------------------------------------------
def run(program, shape, epilogue, how, fault=0):
    """One call: None if launch and memory are the expected ones, else how many outputs differ and whether other bytes do."""
    order, seed, fill = how
    sent = shape.sent(epilogue, fill)
    done = slabs.execute(program, seed, order, sent)
    if done.returncode or done.stderr or len(done.stdout) != slabs.HEAD.size + len(sent) - CALL.size:
        raise RuntimeError(f"{program.name}, {title(shape.shape, epilogue)}: exit {done.returncode}, {len(done.stdout)} bytes, {done.stderr[:200]!r}")
    status, *seen, _, message = slabs.HEAD.unpack_from(done.stdout)
    want = [0, 1, *shape.grid(fault), 512, 79872, int(epilogue != WHT64)]
    if [status, *seen[:7]] != want:
        raise RuntimeError(f"{program.name}, {title(shape.shape, epilogue)}: expected status, launch {want}, got {status}, {seen[:7]}, {message.rstrip(bytes(1))!r}")
    got, want = done.stdout[slabs.HEAD.size:], shape.after(epilogue, fill, fault)
    if got == want:
        return None
    at, size = shape.memory(epilogue, fill)[0][3], shape.size(epilogue)
    width = 4 if epilogue == F32 else 2
    wrong = sum(got[i:i + width] != want[i:i + width] for i in range(at, at + size, width))
    return wrong, (got[:at], got[at + size:]) != (want[:at], want[at + size:])


def main(root):
    with tempfile.TemporaryDirectory(prefix="k04-") as directory:
        folder = Path(directory)
        try:
            slabs.stage(root, folder / "cuda")
        except ValueError as e:
            sys.exit(f"INVALID_CASE: {e}")
        slabs.refuse_source(folder)
        shapes, frozen = prepare(folder)
        if not frozen:
            sys.exit("the oracle does not give the frozen bytes")
        probe = folder / "probe.cpp"
        probe.write_text(replaced((HERE.parent / "k04_slabs/probe.cpp").read_text(), PROBE, "the probe"))

        def compiled(cuda, output, *arguments):
            subprocess.run([*slabs.FLAGS, *(f"-I{cuda / x}" for x in ("kernels", "shim", "include")), *map(str, arguments), "-o", str(output)], check=True, timeout=300)
            return output

        def faulty(number, old, new):
            cuda = folder / f"fault{number}"
            slabs.stage(root, cuda)
            kernel = cuda / slabs.KERNEL
            kernel.write_text(replaced(kernel.read_text(), [(old, new)], slabs.KERNEL))
            return compiled(cuda, cuda / "probe.o", "-c", probe)

        with ThreadPoolExecutor(8) as pool:
            cuda = folder / "cuda"
            objects = [pool.submit(compiled, cuda, folder / "probe.o", "-c", probe), pool.submit(compiled, cuda, folder / "ahead.o", "-c", "-DLANES_RUN_AHEAD", probe),
                       *(pool.submit(faulty, *fault[:3]) for fault in FAULTS.values())]
            units = list(pool.map(lambda u: compiled(cuda, folder / f"{u[0]}.o", "-c", slabs.EMU / u[1]), slabs.UNITS.items()))
            program, ahead, *faults = [compiled(cuda, folder / f"probe{i}", job.result(), *units) for i, job in enumerate(objects)]

            # The largest calls first, so that no thread is left alone with one
            jobs = {(s, e): [pool.submit(run, program, shapes[s], e, how) for how in slabs.RUNS[:shapes[s].runs]]
                    for s in sorted(shapes, key=lambda s: -s[1] * s[2] * s[3]) for e in shapes[s].epilogues}
            stops = {f: pool.submit(slabs.execute, program, 1, "ascending", shapes[edges(f)].sent(RELU2, 0xA5)) for f in range(3)}
            alone = {(s, e): pool.submit(run, ahead, shapes[s], e, slabs.RUNS[1]) for s, e in ((small(9), F32), (tiny(9), F32), (edges(BF16), F32))}
            tried = [(what, i, number, s, e, [pool.submit(run, faults[i], shapes[s], e, how, number) for how in slabs.RUNS[1:3]])
                     for i, (what, (number, _, _, calls)) in enumerate(FAULTS.items()) for s, e in calls]

            for s, shape in shapes.items():
                for e in shape.epilogues:
                    if bad := [(how, r) for how, job in zip(slabs.RUNS, jobs[s, e]) if (r := job.result())]:
                        sys.exit(f"MISMATCH: {title(s, e)}: run, (outputs, anything else): {bad}")
                print(f"ok {title(s, shape.epilogues[0]).rsplit(', ', 1)[0]}: grid {shape.grid()}, {shape.runs} runs each, every byte of memory. Largest error of a row: "
                      + ", ".join(f"{EPILOGUES[e]} {shape.errors[e]:.1e}" for e in shape.epilogues))
            for f, job in stops.items():
                done = job.result()
                if done.returncode != -6 or done.stdout or b"an instruction the emulator does not have" not in done.stderr:
                    sys.exit(f"{title(edges(f), RELU2)}: not stopped as expected: {done.returncode} {done.stderr[:200]!r}")
            print("ok NOT COVERED: the three relu2 calls stop at PTX that the emulator does not have, no output")
            for (s, e), job in alone.items():
                bad = job.result()
                if (bad is None) != (s[0] == BF16) or bad and (not bad[0] or bad[1]):
                    sys.exit(f"without the meeting of the lanes, {title(s, e)}: (outputs, anything else): {bad}")
            print("ok control: INT4 and MXFP8 are wrong if the lanes of a warp do not meet before they read its scratch, BF16 is right")
            for what, i, number, s, e, pair in tried:
                if any(bad := [job.result() for job in pair]):
                    sys.exit(f"fault '{what}', {title(s, e)}: not the predicted memory: (outputs, anything else): {bad}")
                a, b = (shapes[s].after(e, 0xA5, n) for n in (0, number))
                width = 4 if e == F32 else 2
                wrong = sum(a[j:j + width] != b[j:j + width] for j in range(0, len(a), width))
                print(f"ok fault, all as predicted: {what}. {title(s, e)}: {wrong} outputs wrong")
    print("K04's prefill on the inputs of 3 Sparkplug tests: synthetic CPU cases. No device parity and no production coverage.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--freeze":
        with tempfile.TemporaryDirectory(prefix="k04-") as directory:
            sys.exit(0 if prepare(Path(directory))[1] else 1)
    main(Path(sys.argv[1]).resolve())
