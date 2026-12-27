#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the slot reduction of Sparkplug's unchanged k06_experts.cu on the CPU emulator.

  check.py SPARKPLUG_ROOT [--falsify]

See README.md. --falsify also builds broken copies of the file, outside the checkout, and checks in which case
and output each one shows. Exit status: 0 pass, 1 fail, 2 a missing prerequisite or a wrong source.
"""
from array import array
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import random
import shutil
import signal
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import oracle  # beside this file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CUDA = Path("crates/sparkplug-cuda")
KERNEL = CUDA / "kernels/k06_experts.cu"
# What adapters/sparkplug/source.sha256 does not pin.
PINNED = {
    KERNEL: "e2ccc70b6a6b965ce194929aeb2c7be148e8a5dd213c714c2dd3d16c6d5e2d58",
    CUDA / "include/sparkplug_s2.h": "f1360be8abd51c2419ee7e99c963ae4df7295b6372881622b9fbcb485415fad7",
}
# The oracle's y and out of the case in which every step before the last rounding is exact
FROZEN = "fc54386a6edd45e9b6962b3f8a079ffd200188923562d55784d25e281c692b1d"
FLAGS = ("-std=c++17 -O1 -Wall -Wno-unused-variable -Wno-unknown-pragmas -Wno-attributes -fno-strict-aliasing -U_FORTIFY_SOURCE "
         "-fno-extern-tls-init -ffp-contract=off").split()
STOPS = {"empty": "a launch of an empty grid", "wide": "more shared memory than a block of the device may have", "shared": "a write past the block's shared memory"}
RUNS = 3
INF, NAN = 0x7F800000, 0x7FC00000


class Case:
    def __init__(self, rows, top_k, k, eps, flags, y, weight):
        self.rows, self.top_k, self.k, self.flags = rows, top_k, k, flags
        self.y, self.weight, self.eps = array("I", y), array("H", weight), oracle.f32([eps])[0]
        self.after, self.out, self.changed = oracle.reduce(self.y, self.weight, rows, top_k, k, self.eps, flags & 1)

    def input(self):
        return struct.pack("<4If", self.rows, self.top_k, self.k, self.flags, self.eps) + self.y.tobytes() + self.weight.tobytes()

    def differs(self, output):
        """The first value that is not the oracle's, or None."""
        ys, outs = len(self.y), self.rows * self.k
        if len(output) != RUNS * (4 * ys + 2 * outs):
            return "no output"
        for run in range(RUNS):
            at = run * (4 * ys + 2 * outs)
            y, out = array("I", output[at:at + 4 * ys]), array("H", output[at + 4 * ys:at + 4 * ys + 2 * outs])
            for i, (want, got) in enumerate(zip(self.after, y)):
                if want != got:
                    return f"y run {run} row {i // self.k // self.top_k} slot {i // self.k % self.top_k} column {i % self.k}: want {want:08x} got {got:08x}"
            untouched = [0xEEEE if run == 1 else 0x5555] * outs
            for i, (want, got) in enumerate(zip(untouched if self.flags & 1 else self.out, out)):
                if want != got and not (want is None and got & 0x7FFF > 0x7F80):
                    return f"out run {run} row {i // self.k} column {i % self.k}: want {'a NaN' if want is None else f'{want:04x}'} got {got:04x}"
        return None


def slots(rng, rows, top_k, k, absent, value):
    """y with a mark, and what an earlier call left behind it, where `absent(row, slot)`."""
    y = array("I")
    for row in range(rows):
        for slot in range(top_k):
            y.extend(oracle.words([rng.uniform(-9, 9) if absent(row, slot) else value(row, slot, i) for i in range(k)]))
            if absent(row, slot):
                y[-k] = oracle.ABSENT
    return y


def scales(rng, k):
    return [rng.randrange(0x3F00, 0x4000) for _ in range(k)]  # 0.5 to 2


def closed():
    """Sums of 1 and 3 whose mean square is 4, and no eps: each step is exact, and 1.5 * weight is often a tie in BF16."""
    rng, rows, top_k, k = random.Random(1), 3, 4, 512
    sums = []
    for _ in range(rows):
        row = [1] * (k * 5 // 8) + [3] * (k * 3 // 8)
        rng.shuffle(row)
        sums.append([v * rng.choice((-1, 1)) for v in row])
    gone = {(1, 0), (1, 2), (2, 3)}
    # The last slot that is there brings the sum to its value.
    last = {row: max(s for s in range(top_k) if (row, s) not in gone) for row in range(rows)}
    parts = [[[rng.randint(-8, 8) for _ in range(k)] for _ in range(top_k)] for _ in range(rows)]
    for row in range(rows):
        others = [s for s in range(top_k) if s != last[row] and (row, s) not in gone]
        parts[row][last[row]] = [sums[row][i] - sum(parts[row][s][i] for s in others) for i in range(k)]
    return Case(rows, top_k, k, 0.0, 0, slots(rng, rows, top_k, k, lambda r, s: (r, s) in gone, lambda r, s, i: parts[r][s][i]), scales(rng, k))


def nano():
    """The model's width. The last row has no route at all. Bit 1 of the flags is another kernel's."""
    rng, rows, top_k, k = random.Random(2), 4, 8, 768
    return Case(rows, top_k, k, 1e-5, 2, slots(rng, rows, top_k, k, lambda r, s: r == 3 or (r + 3 * s) % 5 == 0, lambda r, s, i: rng.gauss(0, 0.7)), scales(rng, k))


def widest():
    """The most slots and columns there can be. Row 0 has only its last slot, row 1 all others. There slot 20 takes away what
    slot 10 added, and with it all that was lost beside it: the sum is that of the slots after them, in this order only."""
    rng, rows, top_k, k = random.Random(3), 2, 32, 8192
    large = {10: 2.0 ** 40, 20: -2.0 ** 40}
    return Case(rows, top_k, k, 1e-5, 0, slots(rng, rows, top_k, k, lambda r, s: (s != 31) == (r == 0), lambda r, s, i: large.get(s) or rng.gauss(0, 1)), scales(rng, k))


def narrow():
    """Fewer columns than threads. NaNs that are nearly the mark, and the mark in another column, are values."""
    rng, rows, top_k, k = random.Random(4), 5, 3, 32
    y = slots(rng, rows, top_k, k, lambda r, s: r == s, lambda r, s, i: rng.gauss(0, 2))
    for row, column, word in ((0, 0, oracle.ABSENT + 1), (1, 0, oracle.ABSENT | 1 << 31), (2, 0, NAN), (3, 1, oracle.ABSENT)):
        y[(row * top_k + (row + 1) % top_k) * k + column] = word
    return Case(rows, top_k, k, 1e-5, 0, y, scales(rng, k))


def special():
    """Rows with an infinity, squares that overflow, subnormal values, and nothing with an eps of 0. Column 256 is the first
    of a second round, which not every thread has."""
    rng, top_k, k = random.Random(5), 2, 288
    rows = [lambda i: struct.unpack("<f", struct.pack("<I", INF))[0] if i == 7 else 1.0, lambda i: 1e25 * (1 - 2 * (i % 2)), lambda i: (i - 100) * 2.0 ** -149,
            lambda i: 0.0, lambda i: -0.0, lambda i: 3e-3 * (i - 140)]
    y = slots(rng, len(rows), top_k, k, lambda r, s: s == r % 2 or r == 3, lambda r, s, i: rows[r](i))
    weight = scales(rng, k)
    weight[:12] = [0, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x7F7F, 0xFF7F, 0x3F80, 0x0001, 0x8001, 0xBF80, 0x0080]
    weight[277:280] = [0x7F7F, 0x8000, 0xFF7F]
    return Case(len(rows), top_k, k, 0.0, 0, y, weight)


def skipped():
    """No norm: the slots are filled, and out and the weight, null in two of the runs, are not touched."""
    rng, rows, top_k, k = random.Random(6), 3, 5, 320
    return Case(rows, top_k, k, 1e-5, 3, slots(rng, rows, top_k, k, lambda r, s: (r + s) % 3 == 0, lambda r, s, i: rng.gauss(0, 1)), scales(rng, k))


def single():
    """One row of one slot. The seed was searched for: its norm depends in the last place on the order of the sums, not on fusing.
    The weights bring the results as near as they can to a tie in BF16, where that place shows, and before that to where it
    matters which two of the three factors are multiplied first."""
    rng, k = random.Random(7077), 2112
    y = slots(rng, 1, 1, k, lambda r, s: False, lambda r, s, i: rng.gauss(0, 1))
    total, choice = array("f", y.tobytes()), range(0x3F00, 0x3F80)
    r, scale = oracle.factor(total, oracle.f32([1e-5])[0], False), oracle.bf16_values(choice)
    weight = []
    for v in total:
        results, others = oracle.scaled([v] * len(choice), r, scale), oracle.scaled(scale, r, [v] * len(choice))
        near = [(oracle.bf16(a) == oracle.bf16(b), abs(word % 65536 - 32768)) for a, b, word in zip(results, others, oracle.words(results))]
        weight.append(min(zip(near, choice))[1])
    return Case(1, 1, k, 1e-5, 0, y, weight)


CASES = {make.__name__: make for make in (closed, nano, widest, narrow, special, skipped, single)}
# The text, what takes its place, and what must show first in each of the cases, in their order; "-" where nothing can.
FAULTS = {
    "any NaN taken for the mark": ("if (__float_as_uint(y[(uint64_t)s * KL]) == kAbsent)", "if (y[(uint64_t)s * KL] != y[(uint64_t)s * KL])", "- - - y - - -"),
    "the mark's sign ignored": ("if (__float_as_uint(y[(uint64_t)s * KL]) == kAbsent)", "if ((__float_as_uint(y[(uint64_t)s * KL]) & 0x7FFFFFFFu) == kAbsent)", "- - - y - - -"),
    "the mark looked for in the thread's column": ("if (__float_as_uint(y[(uint64_t)s * KL]) == kAbsent)", "if (__float_as_uint(y[(uint64_t)s * KL + tid % KL]) == kAbsent)", "y y y y y y -"),
    "slots 16 apart taken for one": ("absent |= 1u << s;", "absent |= 1u << (s & 15u);", "- - y - - - -"),
    "the last slot's mark missed": ("  for (uint32_t s = 0; s < p.top_k; s++) {\n    if (__float_as_uint", "  for (uint32_t s = 0; s + 1u < p.top_k; s++) {\n    if (__float_as_uint", "y y y y y y -"),
    "marked slots not filled": ("y[(uint64_t)s * KL + j] = 0.0f;", ";", "y y y y y y -"),
    "marked slots added": ("        y[(uint64_t)s * KL + j] = 0.0f;", "        acc += y[(uint64_t)s * KL + j], y[(uint64_t)s * KL + j] = 0.0f;", "out out out - out - -"),
    "no barrier before the fill": ("absent |= 1u << s;\n  }\n  __syncthreads();", "absent |= 1u << s;\n  }", "y y y y y y -"),
    "no barrier before the warps' sums are read": ("part[tid >> 5] = sq;\n  __syncthreads();", "part[tid >> 5] = sq;", "out out out out out - out"),
    "slots added in reverse": ("    for (uint32_t s = 0; s < p.top_k; s++) {\n      if ((absent", "    for (uint32_t s = p.top_k; s-- > 0u;) {\n      if ((absent", "- - out - - - -"),
    "a round that not every thread has lost": ("j < KL; j += 256u) {\n    float acc", "j < KL / 256u * 256u; j += 256u) {\n    float acc", "- - - y y y out"),
    "half of a warp's squares lost": ("for (int o = 16; o > 0; o >>= 1) sq +=", "for (int o = 8; o > 0; o >>= 1) sq +=", "out out out out out - out"),
    "a warp's squares lost": ("for (uint32_t w = 0; w < 8u; w++) ms +=", "for (uint32_t w = 0; w < 7u; w++) ms +=", "out out out - out - out"),
    "mean of the threads, not of the columns": ("ms / (float)KL + p.eps", "ms / 256.0f + p.eps", "out out out out out - out"),
    "eps not added": ("ms / (float)KL + p.eps", "ms / (float)KL", "- out out - - - out"),
    "weight by thread": ("bf16_to_f32(p.weight[j])", "bf16_to_f32(p.weight[tid])", "out out out - out - out"),
    "a weight behind the last read": ("bf16_to_f32(p.weight[j])", "bf16_to_f32(p.weight[j + 1u])", "signal signal signal signal signal - signal"),
    "BF16 cut off, not rounded": ("f32_to_bf16(sum_s[j] * r * bf16_to_f32(p.weight[j]))", "(uint16_t)(__float_as_uint(sum_s[j] * r * bf16_to_f32(p.weight[j])) >> 16)", "out out out out out - out"),
    "BF16 ties rounded up": ("f32_to_bf16(sum_s[j] * r * bf16_to_f32(p.weight[j]))", "(uint16_t)((__float_as_uint(sum_s[j] * r * bf16_to_f32(p.weight[j])) + 0x8000u) >> 16)", "out - - - - - out"),
    "every row the first of y": ("float* y = p.y + (uint64_t)t * p.top_k * KL;", "float* y = p.y;", "y y y y y y -"),
    "every row the first of out": ("p.out[(uint64_t)t * KL + j] = f32_to_bf16(sum_s", "p.out[j] = f32_to_bf16(sum_s", "out out out out out - -"),
    "norm not skipped": ("  if (p.skip_norm) return;\n", "", "- - - - - signal -"),
    "norm skipped by another flag": ("r.skip_norm = (a->flags & 1u) ? 1u : 0u;", "r.skip_norm = a->flags ? 1u : 0u;", "- out - - - - -"),
    "a slot too many": ("r.top_k = a->top_k;", "r.top_k = a->top_k + 1u;", "signal signal signal signal signal signal signal"),
    "a column too few": ("  r.k_lat = k_lat;", "  r.k_lat = k_lat - 1u;", "y y y y y y out"),
    "a block a slot": ("spk_launch(rt, k_expert_reduce, a->rows, 256,", "spk_launch(rt, k_expert_reduce, a->rows * a->top_k, 256,", "signal signal signal signal signal signal -"),
    "a row without a block": ("spk_launch(rt, k_expert_reduce, a->rows, 256,", "spk_launch(rt, k_expert_reduce, a->rows > 1u ? a->rows - 1u : 1u, 256,", "y y y out y y -"),
    "half a block": ("spk_launch(rt, k_expert_reduce, a->rows, 256,", "spk_launch(rt, k_expert_reduce, a->rows, 128,", "y y y out y y out"),
    "no shared memory for the warps' sums": ("4u * (k_lat + 8u), r)", "4u * k_lat, r)", "shared shared shared shared shared dispatch shared"),
    "shared memory for more warps": ("4u * (k_lat + 8u), r)", "4u * (k_lat + 16u), r)", "dispatch dispatch dispatch dispatch dispatch dispatch dispatch"),
    "launched without the attribute": ("spk_launch(rt, k_expert_reduce,", "spk_launch_alone(rt, k_expert_reduce,", "dispatch dispatch dispatch dispatch dispatch dispatch dispatch"),
    "never launched": ("  spk_launch(rt, k_expert_reduce, a->rows, 256, 4u * (k_lat + 8u), r);\n", "", "y y y y y y out"),
    "the lanes' squares added from the nearest on": ("for (int o = 16; o > 0; o >>= 1) sq +=", "for (int o = 1; o < 32; o <<= 1) sq +=", "- - - - - - out"),
    "the warps' squares added in reverse": ("for (uint32_t w = 0; w < 8u; w++) ms +=", "for (uint32_t w = 8; w-- > 0u;) ms +=", "- - - - - - out"),
    "the warps' squares added in pairs": ("for (uint32_t w = 0; w < 8u; w++) ms += part[w];", "ms = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));", "- - - - - - out"),
    "eps added before the mean": ("sqrtf(ms / (float)KL + p.eps)", "sqrtf((ms + p.eps * (float)KL) / (float)KL)", "- - - - - - out"),
    "weight times the norm first": ("sum_s[j] * r * bf16_to_f32(p.weight[j])", "sum_s[j] * (r * bf16_to_f32(p.weight[j]))", "- - - - - - out"),
    "a quotient, not a product": ("sum_s[j] * r * bf16_to_f32(p.weight[j])", "sum_s[j] / sqrtf(ms / (float)KL + p.eps) * bf16_to_f32(p.weight[j])", "- - - - - - out"),
    "one slot not normalized": ("r.skip_norm = (a->flags & 1u) ? 1u : 0u;", "r.skip_norm = (a->flags & 1u) || a->top_k == 1u;", "- - - - - - out"),
    "one row not launched": ("  spk_launch(rt, k_expert_reduce, a->rows, 256, 4u * (k_lat + 8u), r);", "  if (a->rows > 1u) spk_launch(rt, k_expert_reduce, a->rows, 256, 4u * (k_lat + 8u), r);", "- - - - - - out"),
    "one row launched without the attribute": ("  spk_launch(rt, k_expert_reduce, a->rows, 256, 4u * (k_lat + 8u), r);", "  if (a->rows == 1u) spk_launch_alone(rt, k_expert_reduce, a->rows, 256, 4u * (k_lat + 8u), r); else spk_launch(rt, k_expert_reduce, a->rows, 256, 4u * (k_lat + 8u), r);", "- - - - - - dispatch"),
}


def invalid(why):
    print(f"INVALID_CASE: {why}")
    sys.exit(2)


def compiled(out, sparkplug, source, *extra):
    cuda = sparkplug / CUDA
    includes = [ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include", *(cuda / x for x in ("kernels", "shim", "include"))]
    subprocess.run(["g++", *FLAGS, *extra, *(f"-I{x}" for x in includes), "-c", source, "-o", out], check=True, timeout=180)
    return out


def execute(program, *arguments):
    return subprocess.run([program, *arguments], capture_output=True, text=True, timeout=60)


def judge(program, folder, name, case):
    """What shows first in a case, and where; (None, "MATCH ...") if nothing does."""
    output = folder / f"{Path(program).name}.{name}.out"
    run = execute(program, folder / f"{name}.in", output)
    if run.returncode < 0:
        stopped = [stop for stop, message in STOPS.items() if run.returncode == -signal.SIGABRT and message in run.stderr]
        return (stopped or ["signal"])[0], run.stderr.strip() or signal.Signals(-run.returncode).name
    where = case.differs(output.read_bytes())
    output.unlink()
    if where:
        return where.split()[0], where
    if run.returncode:
        return (run.stdout.split() + ["status"] * 3)[2].strip(":"), run.stdout.partition("\n")[0]
    return None, f"MATCH, {len(case.after)} words of y, {0 if case.flags & 1 else len(case.out)} of out, {case.out.count(None)} NaNs, {case.changed} open"


def main():
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["--falsify"]):
        sys.exit(__doc__)
    if sys.byteorder != "little" or not sys.platform.startswith("linux"):
        invalid("needs little-endian Linux")
    for tool in ("g++", "sha256sum"):
        if not shutil.which(tool):
            invalid(f"{tool} is missing")
    sparkplug = Path(sys.argv[1]).resolve()
    for path, digest in PINNED.items():
        if not (sparkplug / path).is_file() or hashlib.sha256((sparkplug / path).read_bytes()).hexdigest() != digest:
            invalid(f"{path} is not the pinned one")
    if subprocess.run(["sha256sum", "--strict", "--quiet", "-c", ROOT / "adapters/sparkplug/source.sha256"], cwd=sparkplug).returncode:
        invalid("a header is not the pinned one")
    text = (sparkplug / KERNEL).read_text()

    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(8) as pool:
        folder = Path(directory)
        common = [pool.submit(compiled, folder / f"{i}.o", sparkplug, source) for i, source in enumerate((ROOT / "adapters/sparkplug/runtime.cpp", ROOT / "emu/cuda_emu.cpp"))]

        def program(name, kernel, *extra):
            own = compiled(folder / f"{name}.o", sparkplug, HERE / "launch.cpp", f'-DK06_SOURCE="{kernel}"', *extra)
            subprocess.run(["g++", own, *(x.result() for x in common), "-o", folder / name], check=True, timeout=60)
            return folder / name

        built = pool.submit(program, "reduce", sparkplug / KERNEL)
        made = {name: make() for name, make in CASES.items()}
        for name, case in made.items():
            (folder / f"{name}.in").write_bytes(case.input())

        failed = []
        for name, case in made.items():
            kind, where = judge(built.result(), folder, name, case)
            print(f"{name}: {where}", flush=True)
            failed += [name] if kind else []
        first = made["closed"]
        digest = hashlib.sha256(first.after.tobytes() + array("H", first.out).tobytes()).hexdigest()
        if digest != FROZEN or first.changed:
            failed.append(f"closed is no longer the frozen one: {digest}, {first.changed} open")
        run = execute(built.result(), "refusals")
        print(run.stdout, end="")
        failed += ["refusals"] if run.returncode or run.stdout != "refusals: 24 of 24\n" else []
        for mode in ("empty", "wide"):
            run = execute(built.result(), mode)
            stopped = run.returncode == -signal.SIGABRT and STOPS[mode] in run.stderr
            print(f"{mode}: " + ("stopped, as it must" if stopped else "NOT stopped as expected"))
            failed += [] if stopped else [mode]
        if failed:
            print("FAIL: " + ", ".join(failed))
            return 1
        if len(sys.argv) == 2:
            return 0

        def fault(item):
            i, (old, new, _) = item
            if text.count(old) != 1:
                return f"the text is there {text.count(old)} times", None
            source = folder / f"fault{i}.cu"
            source.write_text(text.replace(old, new))
            broken = program(f"fault{i}", source, "-w")
            found = {name: judge(broken, folder, name, case) for name, case in made.items()}
            return "; ".join(f"{name}: {where}" for name, (kind, where) in found.items() if kind), " ".join(kind or "-" for kind, _ in found.values())

        missed = 0
        for (name, (*_, want)), (where, got) in zip(FAULTS.items(), pool.map(fault, enumerate(FAULTS.values()))):
            missed += got != want
            print(f"{'caught' if got == want else 'FALSIFIER_MISSED'}: {name}: {where}" + ("" if got == want else f" {got}"), flush=True)
        print(f"{len(FAULTS) - missed} of {len(FAULTS)} faults caught where they must show")
        return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
