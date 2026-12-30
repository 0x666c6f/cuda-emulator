"""Replay a GB10's nextafter, copysign, fdim, fmax and fmin of doubles for zeros, both sides of 2^-1022, neighbors, infinities and NaNs, on the CPU and by itself: it needs g++ and
the headers alone.

    python3 -IB tests/pairs_double/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with FP32 subnormals kept and as with -ftz=true, which must not matter: with the header as it is, and as controls with a
copy that has another rule. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
STEP = "((x < y) == (x > 0.0) ? uint64_t(1) : ~uint64_t(0))"
FROM = "if (x == 0.0) return copysign_fp64(bits<double>(uint64_t(1)), y);"
SAME = "if (x == y) return y;"
NAN = "return bits<double>(bits<uint64_t>(y != y ? y : x) | 0x0008000000000000u);"
MAX = "return y != y || x > y || (x == y && !(bits<uint64_t>(x) >> 63)) ? x : y;"
MIN = "return y != y || x < y || (x == y && bits<uint64_t>(x) >> 63) ? x : y;"
FAULTS = {"nextafter in the wrong direction": (STEP, STEP.replace("(x < y) ==", "(x < y) !=")),
          "x for two zeros": (SAME, "if (x == y) return x;"),
          "from 0 to the least normal number": (FROM, FROM.replace("uint64_t(1)", "uint64_t(1) << 52")),
          "from 0 without the sign of y": (FROM, "if (x == 0.0) return bits<double>(uint64_t(1));"),
          "a step over the subnormal numbers": (STEP, STEP + " + (bits<uint64_t>(x) << 1 == uint64_t(1) << 53 && __builtin_fabs(y) < 0x1p-1022 ? 1 - (uint64_t(1) << 52) : 0u)"),
          "the first of two NaNs": (NAN, NAN.replace("y != y ? y : x", "x != x ? x : y")),
          "a signaling NaN stays": (NAN, NAN.replace(" | 0x0008000000000000u", "")),
          "fdim as x - y": ("x <= y ? 0.0 : x - y;", "x - y;"),
          "fmax as x > y ? x : y": (MAX, "return x > y ? x : y;"),
          "fmin of two zeros gives y": (MIN, MIN.replace(" || (x == y && bits<uint64_t>(x) >> 63)", "")),
          "a signaling NaN wins in fmax, as in the C library on ARM": (MAX, "if (y != y && !(bits<uint64_t>(y) & 0x0008000000000000u)) return one_nan_fp64(x, y); " + MAX)}
PAIRS = 668
M, INF = (1 << 63) - 1, 0x7FF << 52


def rule(x, y):
    """The five answers by the definitions, for two words that are no NaN."""
    a, b = (-(v & M) if v >> 63 else v for v in (x, y))  # in the order of the numbers, both zeros at 0
    step = a + (1 if a < b else -1)
    after = y if a == b else (y & ~M) + 1 if a == 0 else (x & ~M) | abs(step)
    if a <= b: less = 0
    elif INF in (a, -b): less = INF
    else:
        try: less = struct.unpack("<Q", struct.pack("<d", float(number(x) - number(y))))[0]
        except OverflowError: less = INF
    x_above = a > b or (a == b and not x >> 63)
    x_below = a < b or (a == b and x >> 63)
    return after, x & M | y & ~M, less, x if x_above else y, x if x_below else y


def number(w): return Fraction(struct.unpack("<d", struct.pack("<Q", w))[0])


def table():
    rows = [line.split() for line in (HERE / "pairs.txt").read_text().splitlines()]
    return [(int(r[0], 16), int(r[1], 16), tuple(int(v, 16) for v in r[2:7]), r[7]) for r in rows]


def replay(job):
    build, mode, fault, emu, work, due = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text, (old, new) = (emu / "device_math.h").read_text(), FAULTS[fault]
        if text.count(old) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    *(["-Wno-misleading-indentation"] if fault else []), HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "pairs.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if wrong else refused == due > 0 if fault == "nextafter in the wrong direction" else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 10 * PAIRS
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    exact = [(x, y, want) for x, y, want, mark in table() if mark == "exact"]
    off = sum(rule(x, y) != want for x, y, want in exact)
    due = 2 * sum(x & M != 0 and x != y for x, y, _ in exact)  # nextafter, by two names, wherever it takes a step from a number that is not 0
    print(f"{off} of {len(exact)} pairs of the table are not as the definitions have it")
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, due) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + (off != 0)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
