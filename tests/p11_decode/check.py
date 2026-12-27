# SPDX-License-Identifier: Apache-2.0
"""Sparkplug's K10 prefill against its K09 decode of one row a step, bit for bit, and both against a scalar oracle.

    python3 tests/p11_decode/check.py SPARKPLUG_GIT_REPOSITORY
    python3 tests/p11_decode/check.py --expected      the inputs and the oracle alone: no kernel is built

Exit 0: every comparison and every fault is as predicted. Exit 1: anything else. See README.md."""

from array import array
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
from math import isfinite, sqrt
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def fixture(name):
    """The checker of another fixture, for its pins and its build. Both have a module named oracle beside them."""
    folder = HERE.parent / name
    sys.path.insert(0, str(folder))
    sys.modules.pop("oracle", None)
    spec = importlib.util.spec_from_file_location(name, folder / "check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path.remove(str(folder))
    return module


k09, k10 = fixture("k09_gdp"), fixture("k10_prefill")
need = k10.need

HEADS, DK, DV, NH, D = SHAPE = 24, 128, 64, 3, 3072
CHANNELS, OD = HEADS * (DK + NH * (DK + DV)), HEADS * DV
WIDTH, STATE = CHANNELS + OD, HEADS * DV * DK * 4
STRIDE, ENTRIES = STATE + CHANNELS * 6, 9
VOFF, RECORD = 4 + NH * DK, 4 + NH * (DK + DV) + DK
CASES = [(16, 48, 1), (17, 63, 1), (31, 7, 0), (70, 1000001, 0), (70, 15, 1), (40, 33, 0), (33, 0, 1)]  # rows, start, ring_out
PASSES = 15, 2, 13, 1  # the rows of the short passes, over and over
ONE, TWO = "k_gdp_prep k_gdp_scan ", "k_gdp_gates k_gdp_prep_rows k_gdp_scan "
STATE_REL, READS_REL = 1e-4, 1e-5  # fixture thresholds against expected.cpp, separate from P-11 equality
# In the last case each head's state decays to nothing. Under FP32's normal range a row may round it by half a step of 2^-149:
# with the case's own decays, never more than 2.5 steps in all, the oracle's own rounding included.
TINY = 2.5 * 2.0 ** -149
FROZEN = {"inputs": "d20d407cd8e059ab1e4f62ce88ca457a09adb53939cd7b18ee5c81c0d9aeff08",
          "answers": "0402f83ddd2aa0bf615d7a310cd9f4ed25423b055de08f9b4749061370692ffc"}
SCAN = "uint8_t* dst = gdp_dst(p, g, r);\n    if (dst != nullptr && live) store8((float*)(dst + soff), tpr, S);\n  }\n  if (live) store8("
MOVE = "      const float vp = __fmul_rn(__fsub_rn(rec[p.voff + j * p.dv + arow], sk), rec[1u + j]);\n#pragma unroll\n" \
       "      for (uint32_t i = 0; i < kEpt; i++) S[i] = "
K10, SHARED = "kernels/k10_prefill.cu", "kernels/k09_gdp.cuh"
FAULTS = {
    "early": (K10, SCAN, SCAN.replace("g, r)", "g, r + 1u)")),
    "swapped": (K10, "idx == 1u ? s1 : idx == 2u ? s2", "idx == 1u ? s2 : idx == 2u ? s1"),
    "unfused": (K10, MOVE + "__fmaf_rn(vp, k[i], S[i]);", MOVE + "__fadd_rn(__fmul_rn(vp, k[i]), S[i]);"),
    "shared": (SHARED, "const float t = __fadd_rn(tot, dt_bias);", "const float t = tot;"),
}


def rel(got, want, *, allowance=0.0):
    """The L2 norm of the difference over that of the FP32 numbers wanted."""
    d2 = w2 = 0.0
    for g, w in zip(array("f", got), array("f", want), strict=True):
        if not (isfinite(g) and isfinite(w)):
            return float("inf")
        d2 += (g - w) ** 2 if abs(g - w) > allowance else 0.0
        w2 += w * w
    return sqrt(d2 / w2) if w2 else 0.0 if d2 == 0 else float("inf")


def final_state(case, got, want, frozen):
    raw = rel(got, want)
    if case == 6 and frozen:
        return raw, rel(got, want, allowance=TINY)
    return raw, raw


def steps_apart(got, want):
    """The most BF16 steps between an output and the FP32 number wanted, but for those under 1e-4 of the RMS."""
    order = lambda h: -(h & 0x7FFF) if h & 0x8000 else h
    values = array("f", want)
    floor = 1e-4 * sqrt(sum(v * v for v in values) / len(values))
    return max((abs(order(g) - order(k10.oracle.bf16_bits(v))) for g, v in zip(array("H", got), values, strict=True)
                if abs(v) > floor or not floor), default=0)


def run(program, data):
    """One launch: the words and the byte strings of what it left, once it has ended well."""
    done = subprocess.run(["nice", "-n", "15", str(program)], input=struct.pack("<I", 1) + data, capture_output=True, timeout=110)
    if done.returncode or done.stderr:
        sys.exit(f"FAIL {program}: exit {done.returncode} {done.stderr.decode(errors='replace')[:300]}")
    out, at = memoryview(done.stdout), 0

    def word():
        nonlocal at
        at += 4
        return struct.unpack("<I", out[at - 4:at])[0]

    def blob():
        nonlocal at
        n = word()
        at += n
        return bytes(out[at - n:at])
    return word, blob


def sized(data):
    return struct.pack("<I", len(data)) + data


def gated_reads(records, rows):
    row = lambda r, h: ((h * rows + r) * RECORD + VOFF) * 4
    return b"".join(records[row(r, h):row(r, h) + DV * 4] for r in range(rows) for h in range(HEADS))


class Inputs:
    def __init__(self, folder, case):
        get = lambda name: (folder / name).read_bytes()
        self.rows, self.start, self.ring_out = CASES[case]
        self.u, self.x, self.before = (get(f"{case}-{n}") for n in ("u", "x", "before"))
        self.weights = [get(f"shared-{n}") for n in ("decay_beta", "conv", "decay_params", "o_norm")]
        self.first = get("shared-S") + self.before
        self.grid = 63 - self.start % 64  # the row that ends on the first position of the grid

    def ring(self):
        return [self.first] + [b"\xFF" * STRIDE] * (ENTRIES - 1)

    def part(self, first, rows):
        return self.u[first * WIDTH * 2:(first + rows) * WIDTH * 2], self.x[first * D * 2:(first + rows) * D * 2]


def stored(before, after, to, what):
    """The ring after a launch that may write entry `to` only."""
    after = [after[i * STRIDE:(i + 1) * STRIDE] for i in range(ENTRIES)]
    if any(a != b for i, (a, b) in enumerate(zip(after, before)) if i != to):
        sys.exit(f"FAIL {what}: another ring entry changed")
    return after


def decode(program, inputs):
    """K09, one row a step, around the ring of nine."""
    ring, out, reads, grid = inputs.ring(), [], [], None
    for r in range(inputs.rows):
        u, x = inputs.part(r, 1)
        head = struct.pack("<15I", *SHAPE, 1, 0, 0, 0, 0, 100 + r, k09.NONE, k09.NONE, 0, 1)
        buffers = [u, x, b"\x77" * (OD * 2), *inputs.weights, b"\x77" * (HEADS * RECORD * 4)]
        entry = struct.pack("<5I", inputs.start + r, r % ENTRIES, 0, ENTRIES, STRIDE)
        word, blob = run(program, head + b"".join(map(sized, buffers)) + entry + sized(b"".join(ring)))
        status, _, kept, said, flags = word(), word(), word(), blob(), word()
        if status or not kept or said or flags:
            sys.exit(f"FAIL K09 row {r}: status {status}, kept {kept}, flags {flags}, {said}")
        out.append(blob())
        reads.append(gated_reads(blob(), 1))
        to = (r + 1) % ENTRIES
        ring = stored(ring, blob(), to, f"K09 row {r}")
        if r == inputs.grid:
            grid = ring[to]
    return {"state": ring[inputs.rows % ENTRIES], "checkpoint": grid, "out": b"".join(out), "reads": b"".join(reads)}


def prefill(program, inputs, short=False):
    """K10 in one pass with u off a word, or in passes of under 16 rows: from entry 0 into ring_out, or on from entry to entry."""
    ring, out, reads, grid, first, at, n = inputs.ring(), [], [], None, 0, 0, 0
    while first < inputs.rows:
        rows = min(PASSES[n % 4], inputs.rows - first) if short else inputs.rows
        to = (at + 1) % ENTRIES if inputs.ring_out else at
        u, x = inputs.part(first, rows)
        head = struct.pack("<14I", *SHAPE, rows, 0, inputs.start + first, at, to, ENTRIES, STRIDE, 0, 7 + n)
        blank = b"\x3C" * STRIDE
        buffers = [u, x, *inputs.weights, struct.pack("<QQ", 1, 0), b"\x77" * (rows * OD * 2),
                   b"\x77" * (rows * HEADS * RECORD * 4), b"".join(ring), blank]
        off = lambda i: struct.pack("<I", 0 if i or short else 2)  # bytes off a word
        word, blob = run(program, head + b"".join(off(i) + sized(b) for i, b in enumerate(buffers)))
        status, kept, said, route = word(), word(), blob(), blob().decode()
        if status or not kept or said or route != (ONE if short else TWO):
            sys.exit(f"FAIL K10 rows {first} to {first + rows}: status {status}, kept {kept}, route {route}, {said}")
        out.append(blob())
        reads.append(gated_reads(blob(), rows))
        ring = stored(ring, blob(), to, f"K10 rows {first} to {first + rows}")
        saved = blob()
        if saved != blank:
            if grid is not None:
                sys.exit("FAIL K10: two checkpoints")
            grid = saved
        first, at, n = first + rows, to, n + 1
    return {"state": ring[at], "checkpoint": grid, "out": b"".join(out), "reads": b"".join(reads)}


def differ(got, want):
    return [name for name in want if got[name] != want[name]]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory(prefix="p11-decode-") as temp, ThreadPoolExecutor(8) as pool:
        out = Path(temp)
        numbers = out / "numbers"
        numbers.mkdir()
        subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", HERE / "expected.cpp", "-o", out / "expected"], check=True, timeout=120)
        subprocess.run([out / "expected"], cwd=numbers, check=True, timeout=60)
        digests = {"inputs": hashlib.sha256(), "answers": hashlib.sha256()}
        for file in sorted(numbers.iterdir()):
            given = file.name.startswith("shared-") or file.name[2:] in ("u", "x", "before")
            digests["inputs" if given else "answers"].update(file.name.encode() + file.read_bytes())
        for name, digest in digests.items():
            same = digest.hexdigest() == FROZEN[name]
            need(same or name == "answers", f"{name} {digest.hexdigest()}" + (" as frozen" if same else ": not the frozen ones. "
                 "Another C library may round exp or log1p differently"))
        if sys.argv[1] == "--expected":
            return

        crates = {name: out / name / "crates/sparkplug-cuda" for name in ("good", *FAULTS)}
        pins = {**k09.PINS, **k10.PINS}
        for module in k09, k10:
            module.materialize(sys.argv[1], crates["good"])
        for name, (path, old, new) in FAULTS.items():
            for pin in pins:
                (crates[name] / pin).parent.mkdir(parents=True, exist_ok=True)
                (crates[name] / pin).write_bytes((crates["good"] / pin).read_bytes())
            text = (crates[name] / path).read_text()
            need(text.count(old) == 1, f"one place for the fault {name}")
            (crates[name] / path).write_text(text.replace(old, new))
        core = [k10.ROOT / "emu/api.cpp", k10.ROOT / "emu/cuda_emu.cpp", k10.ADAPTER / "runtime.cpp"]
        programs = {(name, kernel): out / name / kernel for name in crates for kernel in ("k10", "k09")
                    if kernel == "k10" or name in ("good", "shared")}

        def build(job):
            (name, kernel), module = job, k10 if job[1] == "k10" else k09
            return module.compile_in(crates[name], module.HERE / "launch.cpp", programs[job], core)
        for job, built in zip(programs, pool.map(build, programs)):
            need(built.returncode == 0, "builds: " + " ".join(job), built.stderr)

        cases = [Inputs(numbers, i) for i in range(len(CASES))]
        start = lambda what, name, i, *more: pool.submit(what, programs[name, "k09" if what is decode else "k10"], cases[i], *more)
        faulty = {(name, i): start(prefill, name, i) for name, i in (("early", 0), ("swapped", 0), ("swapped", 1), ("unfused", 0), ("shared", 0))}
        wrong_decode = start(decode, "shared", 0)
        jobs = [(start(decode, "good", i), start(prefill, "good", i), start(prefill, "good", i, True)) for i in range(len(CASES))]

        right = []
        for i, (case, job) in enumerate(zip(cases, jobs)):
            k, whole, short = (j.result() for j in job)
            right.append(k)
            title = "case {}, {} rows from {} into entry {}".format(i, *CASES[i])
            need(not differ(whole, k), f"{title}: one pass leaves K09's bits", differ(whole, k))
            need(not differ(short, k), f"{title}: passes of 15, 2, 13 and 1 rows leave K09's bits", differ(short, k))
            need((k["checkpoint"] is not None) == (case.grid < case.rows), f"{title}: a checkpoint only if the pass reaches the grid")
            want = lambda name: (numbers / f"{i}-{name}").read_bytes()
            frozen = digests["answers"].hexdigest() == FROZEN["answers"]
            raw, tested = final_state(i, k["state"][:STATE], want("S"), frozen)
            print(f"{title}: final state relative L2 raw={raw:.17g} tested={tested:.17g}", flush=True)
            far = tested, rel(k["reads"], want("reads")), steps_apart(k["out"], want("out"))
            exact = k["state"][STATE:] == want("window")
            if k["checkpoint"]:
                far = max(far[0], rel(k["checkpoint"][:STATE], want("grid-S"))), *far[1:]
                exact = exact and k["checkpoint"][STATE:] == want("grid-window")
            need(far[0] <= STATE_REL and far[1] <= READS_REL and far[2] <= 1 and exact,
                 "{}: the oracle's states to {:.1e}, reads to {:.1e}, outputs to {} BF16 step, conv windows exactly".format(title, *far))

        faulty = {key: job.result() for key, job in faulty.items()}
        want = lambda name: (numbers / name).read_bytes()
        got, k = faulty["early", 0], right[0]
        far = rel(got["checkpoint"][:STATE], want("0-grid-early")), rel(got["checkpoint"][:STATE], want("0-grid-S"))
        need(differ(got, k) == ["checkpoint"] and got["checkpoint"][STATE:] == k["checkpoint"][STATE:] and far[0] <= STATE_REL < far[1],
             "early: only the checkpoint's state differs, and is that of the row before: {:.1e} from it, {:.1e} from the right one".format(*far))

        got, k = faulty["swapped", 1], right[1]
        old, new = cases[1].before, cases[1].u
        window = b"".join(old[c * 6 + 4:c * 6 + 6] + old[c * 6 + 2:c * 6 + 4] + new[c * 2:c * 2 + 2] for c in range(CHANNELS))
        need(differ(got, k) == ["checkpoint"] and got["checkpoint"] == k["checkpoint"][:STATE] + window,
             "swapped: in case 1 only the checkpoint's conv window differs, byte for byte as predicted")
        need(not differ(faulty["swapped", 0], right[0]), "swapped: case 0 cannot find it")

        got, k = faulty["unfused", 0], right[0]
        far = rel(got["state"][:STATE], want("0-S")), rel(got["reads"], want("0-reads"))
        need({"state", "reads"} <= set(differ(got, k)) and far[0] <= STATE_REL and far[1] <= READS_REL,
             "unfused: other bits than K09's, and too close to the oracle for its bounds: {:.1e} and {:.1e}".format(*far))

        got, k = faulty["shared", 0], wrong_decode.result()
        far = rel(got["state"][:STATE], want("0-S")), rel(got["reads"], want("0-reads"))
        need(not differ(got, k) and far[0] > STATE_REL and far[1] > READS_REL,
             "shared: K10 and K09 agree to the bit, and only the oracle finds it: {:.1e} and {:.1e}".format(*far))
    print("K10 against K09, synthetic, on the CPU. The fused kernel does not run. No device parity and no production coverage.")


if __name__ == "__main__":
    main()
