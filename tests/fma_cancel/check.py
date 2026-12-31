"""Replay a GB10's fmaf where x * y and z cancel near 2^-126, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/fma_cancel/check.py [PREFIX]

It first works out each answer in whole fractions, which the words of the table have to be. Then it builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as
with -ftz=true: with the header as it is, and as controls with a copy that follows another rule. The controls have to be refused for exactly the sets that they change. PREFIX is the
include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
MINUS, LEAST, ONE = 0x80000000, 0x00800000, 0x3F800000


def number(w): return Fraction(struct.unpack("<f", struct.pack("<I", w))[0])


def fused(x, y, z, ftz):
    """x * y + z rounded once, a tie to the even number. With ftz subnormal operands are 0, and so is an answer below 2^-126 before the rounding."""
    if ftz: x, y, z = (w if w & ~MINUS >= LEAST else w & MINUS for w in (x, y, z))
    product = (x ^ y) & MINUS
    v = number(x) * number(y) + number(z)
    if v == 0: return z & MINUS if number(x) * number(y) == 0 and product == z & MINUS else 0  # what cancels is +0
    sign, size = MINUS * (v < 0), abs(v)
    if ftz and size < Fraction(1, 2**126): return sign
    e = size.numerator.bit_length() - size.denominator.bit_length()
    if Fraction(2)**e > size: e -= 1
    unit = Fraction(2)**max(e - 23, -149)
    return sign | struct.unpack("<I", struct.pack("<f", float(round(size / unit) * unit)))[0]


def cancels(x, y, z, ftz):
    if ftz: x, y, z = (w if w & ~MINUS >= LEAST else 0 for w in (x, y, z))
    return number(z) != 0 and number(x) * number(y) == -number(z)


HEAD = "  static float fma(float a, float b, float c) {\n    if (!FTZ) return fma_rn(a, b, c);\n"
# name: the text that gives the answer, with r as the right one, and what the right word w becomes
FAULTS = {"2^-126 taken for subnormal": ("abs(r) == 0x1p-126f ? word(code(r) & 0x80000000u) : r", lambda x, y, z, ftz, w: w & MINUS if w & ~MINUS == LEAST else w),
          "-0 for what cancels": ("in(a) * double(in(b)) == -double(in(c)) && in(c) != 0.0f ? -0.0f : r", lambda x, y, z, ftz, w: MINUS if cancels(x, y, z, ftz) else w),
          "a tie at 2^-150 rounded up": ("!FTZ && c == 0.0f && ::fabs(double(a) * b) == 0x1p-150 ? word(code(r) | 1u) : r",
                                         lambda x, y, z, ftz, w: w | 1 if not ftz and z & ~MINUS == 0 and abs(number(x) * number(y)) == Fraction(1, 2**150) else w),
          "the product rounded first": ("(void(r), add(mul(a, b), c))", lambda x, y, z, ftz, w: fused(fused(x, y, (x ^ y) & MINUS, ftz), ONE, z, ftz))}


def table(): return [([int(v, 16) for v in line.split()[1:4]], [int(v, 16) for v in line.split()[4:6]]) for line in (HERE / "sets.txt").read_text().splitlines()]


def replay(job):
    build, mode, fault, emu, work, due, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text = (emu / "device_math.h").read_text()
        if text.count(HEAD) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(HEAD, f"  static float fma(float a, float b, float c) {{ const float r = right_fma(a, b, c); return {FAULTS[fault][0]}; }}\n" + HEAD.replace("fma(float a", "right_fma(float a")))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "sets.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        good = refused == (asked if wrong else due[fault, mode] if fault else 0)
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good or asked != total
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    wrong = [s for s, words in rows if [fused(*s, False), fused(*s, True)] != words]
    print(f"{len(rows) - len(wrong)} of {len(rows)} sets have the words that the definition gives")
    due = {(name, mode): 3 * sum(changes(*s, ftz, words[ftz]) != words[ftz] for s, words in rows) for name, (_, changes) in FAULTS.items() for ftz, mode in enumerate(MODES)}  # by three names
    runs = [(b, m, fault) for b in BUILDS for m in MODES for fault in (None, *FAULTS) if fault is None or due[fault, m]]  # with -ftz=true a product of 2^-150 is 0 in any case
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(*run, emu, work, due, 3 * len(rows)) for run in runs]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + len(wrong)
    print(f"{len(done)} builds, {bad} runs or sets not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
