"""Replay a GB10's hypotf where a plain square overflows or gets subnormal and the length does not, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/hypot_scale/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that takes plain
squares, everywhere or on one side of a bound alone. Each control has to be refused for exactly the answers that it changes by the arithmetic of whole fractions. PREFIX is the
include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from math import isqrt

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
REST = "    return eq(low, 0.0f) ? high : length(high, squares(mul(t, t), k, high));\n"
INF, LEAST = 0x7F800000, Fraction(1, 2**126)
# Where the larger number, as a word, gets plain squares
PLAIN = {"plain squares": (0, INF), "a scale from 2^65 on": (0x5F800000, 0x60000000), "plain squares up to 2^64, though the sum overflows": (0x5F000000, 0x5F800000),
         "plain squares down to 2^-64": (0x1F800000, 0x20000000), "plain squares from 2^-63 on, though the smaller one is subnormal": (0x20000000, 0x20800000)}
FAULTS = {name: f"    if (code(high) >= {a}u && code(high) < {b}u) return O::sqrt(squares(mul(low, low), 1.0f, high));\n{REST}" for name, (a, b) in PLAIN.items()}
OVER = "infinity from 2^127 on"
FAULTS[OVER] = "    const float r = length(high, squares(mul(t, t), k, high));\n    if (r >= 0x1p127f && high < 0x1p127f) return kInf;\n" + REST


def number(w): return Fraction(struct.unpack("<f", struct.pack("<I", w))[0])


def near(v, ftz):
    """A whole fraction that is not negative as the nearest float, a tie to the even one; None for infinity. ftz: 0 below 2^-126."""
    if v == 0 or (ftz and v < LEAST): return Fraction(0)
    e = v.numerator.bit_length() - v.denominator.bit_length()
    if Fraction(2)**e > v: e -= 1
    unit = Fraction(2)**max(e - 23, -149)
    r = round(v / unit) * unit
    return r if r < 2**128 else None


def root(v, ftz):
    """The square root, rounded once: cut to far more places than a float has, with the last one set for what was lost."""
    n = v * 2**400
    r = isqrt(int(n))
    return near(Fraction(2 * r + (r * r != n), 2**201), ftz)


def plain(x, y, ftz):
    a, b = sorted((number(x & 0x7FFFFFFF), number(y & 0x7FFFFFFF)))
    low = near(a * a, ftz)
    total = None if low is None else near(b * b + low, ftz)
    return None if total is None else root(total, ftz)


def table():
    rows = [line.split() for line in (HERE / "pairs.txt").read_text().splitlines()]
    return [(int(r[1], 16), int(r[2], 16), {"keep": int(r[3], 16), "ftz": int(r[4], 16)}) for r in rows]


def due(rows, fault, mode):
    larger = lambda x, y: max(x & 0x7FFFFFFF, y & 0x7FFFFFFF)
    if fault == OVER: return 3 * sum(want[mode] >= 0x7F000000 > larger(x, y) for x, y, want in rows)
    a, b = PLAIN[fault]
    return 3 * sum(a <= larger(x, y) < b and plain(x, y, mode == "ftz") != number(want[mode]) for x, y, want in rows)  # by three names


def replay(job):
    build, mode, fault, emu, work, exact, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text = (emu / "device_math.h").read_text()
        if text.count(REST) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(REST, FAULTS[fault]))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], *(["-Wno-type-limits"] if fault else []),
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "pairs.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        good = refused == asked if wrong else refused == exact[fault, mode] > 0 if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good or asked != total
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    length = [root(number(x & 0x7FFFFFFF)**2 + number(y & 0x7FFFFFFF)**2, False) for x, y, _ in rows]
    off = [abs(want[m] - struct.unpack("<I", struct.pack("<f", float(r)))[0]) for (_, _, want), r in zip(rows, length) for m in MODES]
    print(f"{off.count(0)} of {len(off)} words of the table are the length rounded once, {sum(v > 1 for v in off)} are more than one place off")
    exact = {(fault, mode): due(rows, fault, mode) for fault in FAULTS for mode in MODES}
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, exact, 3 * len(rows)) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + (max(off) > 1)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
