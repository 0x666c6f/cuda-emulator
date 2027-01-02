"""Replay a GB10's trunc, floor, ceil, rint, nearbyint, round, lrint, llrint, lround and llround of doubles for zeros, subnormal numbers, whole numbers, halves and their neighbors,
infinities and NaNs, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/whole_double/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with FP32 subnormals kept and as with -ftz=true, which must not matter: with the header as it is, and as controls with a
copy that rounds wrongly. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import math, os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
NAMES = ["trunc", "floor", "ceil", "rint", "round", "lrint", "lround"]  # the columns of numbers.txt; nearbyint is rint, and llrint and llround are lrint and lround
EVEN = "rest > tie || (rest == tie && (w & one))"
TIES = f"HOW == kEven ? {EVEN} : HOW == kAway && rest >= tie;"
BELOW = "HOW == kEven ? a > half : HOW == kAway && a >= half;"
NAN = "return bits<double>(w | 0x0008000000000000u);\n  if (e >= 1075u)"
ENDS = "return v >= 0x1p63 ? 9223372036854775807ll : v >= -0x1p63 ? int64_t(v) : -9223372036854775807ll - 1;"


def macro(name, how, other): return f"CUDA_EMU_MATH_ROUND({name}, {how})", f"CUDA_EMU_MATH_ROUND({name}, {other})"


# One rule in the place of another: refused for exactly the inputs where the two differ. The names are the columns that are compared.
SWAPS = {"nearbyint with halves away from zero": ("rint", "round"), "round with halves to the even": ("round", "rint"), "trunc as floor": ("trunc", "floor"), "floor as trunc": ("floor", "trunc"),
         "ceil as trunc": ("ceil", "trunc")}
FAULTS = {"nearbyint with halves away from zero": macro("nearbyint", "kEven", "kAway"), "round with halves to the even": macro("round", "kAway", "kEven"), "trunc as floor": macro("trunc", "kCut", "kDown"),
          "floor as trunc": macro("floor", "kDown", "kCut"), "ceil as trunc": macro("ceil", "kUp", "kCut"),
          "halves to the odd number": (TIES, TIES.replace("(w & one)", "!(w & one)")),
          "halves toward zero": (TIES, TIES.replace(EVEN, "rest > tie")),
          "0.5 to 1 for all": (BELOW, BELOW.replace("a > half", "a >= half")),
          "0 without its sign": ("return bits<double>(sign | (up ?", "return bits<double>((up ? sign : 0u) | (up ?"),
          "2^51 and above taken as whole": ("if (e >= 1075u) return x;", "if (e >= 1074u) return x;"),
          "a NaN keeps signaling": (NAN, NAN.replace("w | 0x0008000000000000u", "w")),
          "0 for a NaN as an integer": (ENDS, "return v != v ? 0 : " + ENDS[7:]),
          "the least integer past both ends": (ENDS, ENDS.replace("? 9223372036854775807ll", "? -9223372036854775807ll - 1"))}
NUMBERS = 422


def word(v): return struct.unpack("<Q", struct.pack("<d", v))[0]


def rule(w):
    """The seven answers by the definitions, for a word that is a number."""
    sign, x = w >> 63, Fraction(struct.unpack("<d", struct.pack("<Q", w))[0])
    away = math.floor(abs(x) + Fraction(1, 2)) * (-1 if sign else 1)
    whole = [math.trunc(x), math.floor(x), math.ceil(x), round(x), away]
    return [word(float(v)) | sign << 63 for v in whole] + [v & (1 << 64) - 1 for v in whole[3:]]


def table(): return [([int(v, 16) for v in line.split()[:-1]], line.split()[-1]) for line in (HERE / "numbers.txt").read_text().splitlines()]


def unlike():
    """The answers that each swap changes: two for each input where the rules differ."""
    return {name: 2 * sum(r[1 + NAMES.index(a)] != r[1 + NAMES.index(b)] for r, _ in table()) for name, (a, b) in SWAPS.items()}


def replay(job):
    build, mode, fault, emu, work, due = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text, (old, new) = (emu / "device_math.h").read_text(), FAULTS[fault]
        if text.count(old) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "numbers.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if wrong else refused == due[fault] > 0 if fault in due else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 20 * NUMBERS
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    off, due = sum(rule(r[0]) != r[1:] for r, mark in table() if mark == "exact"), unlike()
    print(f"{off} of {sum(mark == 'exact' for _, mark in table())} numbers of the table are not rounded by the definitions")
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, due) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + (off != 0)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
