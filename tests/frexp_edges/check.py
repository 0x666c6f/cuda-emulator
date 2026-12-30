"""Replay a GB10's frexpf for zeros, subnormal numbers, powers of two and their neighbors, infinities and NaNs, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/frexp_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that
gives a wrong exponent or fraction. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
EXPONENT = "*exponent = int(e) - (low ? 150 : 126);"
FRACTION = "return word((code(v) & 0x807FFFFFu) | 0x3F000000u);"
LOW = "const bool low = lt(a, 0x1p-126f);"
END = "{ *exponent = 0; return add(v, v); }"
FAULTS = {"an exponent one too large": (EXPONENT, EXPONENT.replace("150 : 126", "149 : 125")),
          "the exponent of a fraction from 1 on, as ilogbf": (EXPONENT, EXPONENT.replace("150 : 126", "151 : 127")),
          "a subnormal exponent one too large": (EXPONENT, EXPONENT.replace("150", "149")),
          "subnormal numbers not scaled": (LOW, "const bool low = false;"),
          "2^-126 as subnormal, not scaled back": (EXPONENT, EXPONENT.replace("(low ? 150 : 126)", "(low || a == 0x1p-126f ? 150 : 126)")),
          "a fraction without its sign": (FRACTION, FRACTION.replace("0x807FFFFFu", "0x007FFFFFu")),
          "0 without its sign": (END, END.replace("add(v, v)", "a == 0.0f ? 0.0f : add(v, v)")),
          "exponent 129 for infinity and NaN": (END, END.replace("= 0;", "= e == 255u ? 129 : 0;"))}
NO_EFFECT = ("ftz", "a subnormal exponent one too large"), ("ftz", "subnormal numbers not scaled")  # they are 0 there
NUMBERS = 1672


def numbers(mode):
    """The answers that have an exponent: three for each input that is a number and, once flushed, not 0."""
    rows = [line.split() for line in (HERE / "numbers.txt").read_text().splitlines()]
    return 3 * sum(0 < int(r[1 + 2 * (mode == "ftz")], 16) & 0x7FFFFFFF < 0x7F800000 for r in rows)


def replay(job):
    build, mode, fault, emu, work = job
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
        good = refused == total if wrong else refused == numbers(mode) if fault == "an exponent one too large" else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('exponents made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 3 * NUMBERS
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work) for b in BUILDS for m in MODES for fault in (None, *FAULTS) if (m, fault) not in NO_EFFECT]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
