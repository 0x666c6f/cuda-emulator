"""Replay a GB10's fmodf for x of 2^23 * y and 2^24 * y where the estimate of the quotient is off, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/fmod_multiples/check.py [PREFIX]

It first works out each rest in whole fractions, which the words of the table have to be. Then it builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as
with -ftz=true: with the header as it is, and as controls with a copy that corrects the quotient wrongly or takes the short way too far. The controls have to be refused for exactly
the pairs that the table marks. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
# name: the text of the header, the text in its place, and the mark of the pairs that it changes
FAULTS = {"a rest of -|y| corrected twice": ("lt(r, neg(b)) ? add(add(n, -1.0f), -1.0f)", "le(r, neg(b)) ? add(add(n, -1.0f), -1.0f)", "large"),
          "the short way up to 2^24": ("if (le(a, far)) {", "if (le(a, mul(b, 0x1p24f))) {", "far")}


def number(w): return Fraction(struct.unpack("<f", struct.pack("<I", w & 0x7FFFFFFF))[0])
def table(): return [line.split() for line in (HERE / "pairs.txt").read_text().splitlines()]


def exact(row):
    """The rest with the sign of x, and with -ftz=true a subnormal one as 0. No number of the table is subnormal."""
    x, y, keep, ftz = (int(v, 16) for v in row[:4])
    w = struct.unpack("<I", struct.pack("<f", float(number(x) % number(y))))[0] | (x & 0x80000000)
    return min(x & 0x7FFFFFFF, y & 0x7FFFFFFF) >= 0x00800000 and keep == w and ftz == (w if w & 0x7FFFFFFF >= 0x00800000 else w & 0x80000000)


def replay(job):
    build, mode, fault, emu, work, due, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text, (old, new, _) = (emu / "device_math.h").read_text(), FAULTS[fault]
        if text.count(old) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "pairs.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        good = refused == (asked if wrong else due[fault] if fault else 0)
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good or asked != total
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    wrong = [row for row in rows if not exact(row)]
    print(f"{len(rows) - len(wrong)} of {len(rows)} pairs have the exact rest", *wrong[:3])
    due = {name: 3 * sum(mark in row[4].split("+") for row in rows) for name, (_, _, mark) in FAULTS.items()}  # by three names
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, due, 3 * len(rows)) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + len(wrong)
    print(f"{len(done)} builds, {bad} runs or pairs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
