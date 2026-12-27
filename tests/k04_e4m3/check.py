"""Check the FP32 to E4M3 conversion of K04's FP8 path, alone and inside Sparkplug's unchanged k04_fp8.cu.

    python3 -IB tests/k04_e4m3/check.py [SPARKPLUG_GIT_REPOSITORY]

Without the repository only the conversion alone is checked."""

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
import random
import shutil
import signal
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE, ROOT, compiler, includes, run, sparkplug

ABORT = -signal.SIGABRT
NAN = "cuda_emu: a NaN to E4M3, whose sign PTX leaves open ("
TRAP = "cuda_emu: the kernel called __trap ("
PTX = "cuda_emu: an instruction the emulator does not have ("
EVEN, AWAY = "(rest == half && (q & 1u))", "(rest == half)"  # the seeded mutant: ties away from zero
NANS = ("7f800001", "7fc00000", "7fffffff", "ff800001", "ffc00000", "ffffffff")

# The oracle: the 127 finite magnitudes, and between two of them the exact middle, which goes to the even code.
VALUES = [Fraction(c & 7 | (8 if c >> 3 else 0)) * Fraction(2) ** (max(c >> 3, 1) - 10) for c in range(127)]
MIDDLES = [(a + b) / 2 for a, b in zip(VALUES, VALUES[1:])]


def bits(value):
    word = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    assert Fraction(struct.unpack("<f", struct.pack("<I", word))[0]) == value
    return word


FIRST = [0] + [bits(m) + (c & 1) for c, m in enumerate(MIDDLES, 1)]  # the first FP32 magnitude of each code


def code(value, negative):
    at = bisect_right(MIDDLES, value)
    if at and MIDDLES[at - 1] == value and at & 1:
        at -= 1
    return at | negative << 7


def bf16(word):
    e, m = word >> 7 & 255, word & 127
    return Fraction(m | (128 if e else 0)) * Fraction(2) ** (max(e, 1) - 134)


def operands(x, k):
    """The bytes fp8.cuh describes: K in the order of the fragments of B, then the row's scale and 15 zeros. And the ties
    that go down to an even code."""
    q, ties = bytearray(), 0
    for r in range(0, len(x), k):
        row = x[r:r + k]
        top = max(bf16(w) for w in row)
        scale = next(s for s in range(1, 255) if top <= 448 * Fraction(2) ** (s - 127))
        unit = Fraction(2) ** (127 - scale)
        for group in range(0, k, 32):
            for t in range(4):
                for i in (*range(4 * t, 4 * t + 4), *range(16 + 4 * t, 20 + 4 * t)):
                    w = row[group + (i & 16) + 2 * (i >> 2 & 3) + (i & 1) + 8 * (i >> 1 & 1)]
                    value = bf16(w) * unit
                    q.append(code(value, w >> 15))
                    at = bisect_right(MIDDLES, value)
                    ties += bool(at and MIDDLES[at - 1] == value and at & 1)
        q += bytes((scale, *[0] * 15))
    return bytes(q), ties


def activations(k):
    """13 rows of finite BF16 whose scales reach both ends of their range."""
    draw = random.Random(k)
    any_, near = lambda lo, hi: draw.getrandbits(1) << 15 | draw.randrange(lo, hi), []
    for top in (0x4320, 0x4360, 0x4361, 0x3F80, 0x7F7F, 0x0480, 0x04E0, 0x04E1, 0x0500):  # 1.75 is the last mantissa that fits
        near.append([top] + [any_(max(top - 18 * 128, 0), top) for _ in range(k - 1)])
    rows = [[draw.choice((0, 0x8000)) for _ in range(k)], [any_(0, 0x7F80) for _ in range(k)], [any_(0, 0x80) for _ in range(k)],
            [i % 2 << 15 | 0x4360 - i % 2048 for i in range(k)], *near]
    for row in rows[4:]:
        draw.shuffle(row)
    return [w for row in rows for w in row], len(rows)


def need(good, what, detail=""):
    if not good:
        sys.exit(f"FAIL {what} {detail}")
    print("ok", what, flush=True)


def alone(out):
    table = " ".join(f"{f:x}" for f in FIRST)
    mutant = out / "mutant"
    mutant.mkdir()
    header = (HERE / "e4m3_pack.h").read_text()
    need(header.count(EVEN) == 1, "the mutant's text is there once")
    (mutant / "e4m3_pack.h").write_text(header.replace(EVEN, AWAY))
    shutil.copy(HERE / "check.cpp", mutant)
    core = [f"-I{ROOT / 'emu'}", f"-I{ROOT / 'emu/include'}"]
    compiler("-O2", "-Werror", *core, "-c", ROOT / "emu/cuda_emu.cpp", "-o", out / "emu.o")
    for folder, name in ((HERE, "check"), (mutant, "check_mutant")):
        compiler("-O2", "-Werror", *core, folder / "check.cpp", out / "emu.o", "-o", out / name)
    go = lambda *a: run(*a, input=table, text=True)
    with ThreadPoolExecutor(2) as pool:
        for sign, r in zip("+-", pool.map(lambda s: go(out / "check", "scan", s), "+-")):
            need((r.returncode, r.stdout) == (0, f"{0x7F800001} values\n"), f"every FP32 value of sign {sign} up to infinity: {r.stdout.strip()}", r.stderr)
    r = go(out / "check")
    need((r.returncode, r.stdout) == (0, "64516 pairs\n"), "the low byte is the first argument: 64516 pairs", r.stdout)
    for word in NANS:
        for place in ("lo", "hi"):
            r = go(out / "check", "nan", word, place)
            need(r.returncode == ABORT and r.stderr.startswith(NAN), f"refuses NaN {word} {place}", r.stderr)
    r = go(out / "check_mutant", "scan", "+")
    need((r.returncode, r.stdout) == (1, f"{FIRST[1] - 1:08x}: 01, not 00\n"), f"the scan rejects ties away from zero: {r.stdout.strip()}", r.stdout)
    return mutant


def kernel(out, crate, mutant):
    include = includes(ROOT, crate)
    objects = [out / "emu.o", out / "runtime.o"]
    compiler("-O2", *include, "-c", ROOT / "adapters/sparkplug/runtime.cpp", "-o", objects[1])
    arch = "-D__CUDA_ARCH_SPECIFIC__=1210"  # selects fp8.cuh's PTX; without it the same calls end in __trap
    builds = {"trapped": [], "ptx": [arch], "converted": ["-DCONVERT"], "converted_ptx": ["-DCONVERT", arch],
              "filled": ["-DCONVERT", "-DFILL"], "filled_ptx": ["-DCONVERT", "-DFILL", arch], "mutant": ["-DCONVERT", f"-I{mutant}"]}
    for name, options in builds.items():  # a quoted include looks in the folder of its source first
        source = HERE / "kernel.cpp"
        if name == "mutant":
            source = shutil.copy(source, mutant)
        compiler("-O2", *options, *include, source, *objects, "-o", out / f"k_{name}")
    print("ok k04_fp8.cu compiles unchanged in", len(builds), "builds", flush=True)

    def go(name, mode, x, k, rows, blocks):
        return run(out / f"k_{name}", mode, k, rows, blocks, input=struct.pack(f"<{len(x)}H", *x))

    for k in (64, 576, 4096):
        x, rows = activations(k)
        want, ties = operands(x, k)
        for blocks in (1, 5, rows):
            for name in ("converted", "converted_ptx"):
                r = go(name, "quant", x, k, rows, blocks)
                need(r.returncode == 0 and r.stdout == want, f"k_fp8_quant {name}, {rows} x {k}, {blocks} blocks: {len(want)} bytes", f"exit {r.returncode} {r.stderr[:200]}")
        r = go("mutant", "quant", x, k, rows, 5)
        wrong = sum(a != b for a, b in zip(r.stdout, want))
        need(r.returncode == 0 and len(r.stdout) == len(want) and wrong == ties > 0, f"the kernel shows the mutant at its {ties} ties of {len(x)}", f"{wrong} differ")

    # The first stop of the whole call: the conversion, then the zero-filling copy, then the mma. By closure.py the only
    # __trap left in `filled` is the one in place of the mma.
    x, rows = activations(64)
    want, _ = operands(x, 64)
    for name, stop, complete in (("trapped", TRAP, False), ("ptx", PTX, False), ("converted", PTX, True),
                                 ("filled", TRAP, True), ("filled_ptx", PTX, True)):
        r = go(name, "call", x, 64, rows, 1)
        said = r.stderr.decode()
        need(r.returncode == 0 and said.startswith(stop) and (r.stdout == want) == complete,
             f"spk_linear_fp8 {name}: operands {'complete' if complete else 'incomplete'}, output untouched, then {said.strip()}", f"exit {r.returncode} {said}")
    for word in (0x7F80, 0xFF80, 0x7FC0, 0x7F81):
        r = go("converted", "quant", [0x3F80] * 37 + [word] + [0x3F80] * 26, 64, 1, 1)
        need(r.returncode == ABORT and r.stderr.decode().startswith(NAN), f"k_fp8_quant refuses a row with BF16 {word:04x}", r.stderr)


def main():
    if len(sys.argv) > 2:
        sys.exit("usage: check.py [SPARKPLUG_GIT_REPOSITORY]")
    with tempfile.TemporaryDirectory(prefix="k04-e4m3-") as temp:
        out = Path(temp)
        mutant = alone(out)
        if len(sys.argv) == 2:
            (out / "sparkplug").mkdir()
            kernel(out, sparkplug(sys.argv[1], out / "sparkplug"), mutant)


if __name__ == "__main__":
    main()
